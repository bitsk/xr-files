// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end GPU stereo pixel readback & local control socket regression tests for `xr-files`.

use serde_json::Value;
use std::{
    env, fs,
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use xr_app_sdk::text::GlyphAtlas;
use xr_files::{
    app::{HandControllerInput, SpatialFilesApp, ViewMode},
    control::{self, ControlServer},
    renderer::WgpuSpatialRenderer,
    spatial::{vec3_normalize, EyeView, Pose3D},
};

static GPU_TEST: Mutex<()> = Mutex::new(());

fn window_renderer() -> WgpuSpatialRenderer {
    let gpu = WgpuSpatialRenderer::new_headless().unwrap();
    WgpuSpatialRenderer::new(gpu.device, gpu.queue, wgpu::TextureFormat::Bgra8Unorm, true).unwrap()
}
fn read_window(
    renderer: &mut WgpuSpatialRenderer,
    w: u32,
    h: u32,
    eye: EyeView,
    scene: &xr_files::app::FrameScene,
) -> Vec<u8> {
    let texture = renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("window test capture"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    renderer.render_views(&[(&view, w, h, eye)], scene, 0.);
    xr_files::renderer::readback_texture_rgba(&renderer.device, &renderer.queue, &texture, w, h)
        .unwrap()
}

#[test]
fn wgpu_stereo_workbench_and_treemap3d_render_distinct_parallax_pixels() {
    let _gpu = GPU_TEST.lock().unwrap();
    let tmp = env::temp_dir().join(format!(
        "xr-files-gpu-test-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(tmp.join("空间文档")).unwrap();
    fs::write(
        tmp.join("readme.md"),
        "# openKylin XR Spatial Files\nSIMD + wgpu\n",
    )
    .unwrap();
    fs::write(
        tmp.join("crystal.obj"),
        "v -1 0 0\nv 1 0 0\nv 0 1.5 0\nv 0 0.5 1\nf 1 2 3\nf 1 2 4\n",
    )
    .unwrap();
    fs::write(tmp.join("movie.mp4"), vec![0x55u8; 64 * 1024]).unwrap();

    let mut app = SpatialFilesApp::new(Some(tmp.clone()));
    // Select the 3D OBJ file and wait briefly so background 3D hologram preview finishes
    if let Some((idx, _)) = app
        .all_entries
        .iter()
        .enumerate()
        .find(|(_, e)| e.name == "crystal.obj")
    {
        app.select_single(idx);
    }
    std::thread::sleep(Duration::from_millis(60));

    let mut renderer = WgpuSpatialRenderer::new_headless().expect("init headless Vulkan wgpu");
    let mut glyphs = GlyphAtlas::new();

    let eyes = [
        EyeView {
            position: [-0.032, 1.60, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
            fov: [-0.82, 0.78, 0.76, -0.76],
        },
        EyeView {
            position: [0.032, 1.60, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
            fov: [-0.78, 0.82, 0.76, -0.76],
        },
    ];
    let hands = [
        HandControllerInput::default(),
        HandControllerInput {
            active: true,
            grip_pose: Pose3D {
                position: [0.22, 1.34, -0.32],
                orientation: [0.0, 0.0, 0.0, 1.0],
            },
            aim_origin: [0.22, 1.35, -0.35],
            aim_dir: vec3_normalize([-0.12, 0.10, -1.35]),
            ..Default::default()
        },
    ];

    for mode in [ViewMode::Workbench, ViewMode::Treemap3D] {
        app.set_view_mode(mode);
        let scene = app.step_and_build_scene(&eyes, &hands, &mut glyphs);
        assert!(
            !scene.quads.is_empty(),
            "quads must not be empty in {mode:?}"
        );
        assert!(
            !scene.solid_vertices.is_empty(),
            "3D solid vertices must not be empty in {mode:?}"
        );
        renderer.sync_textures(
            &mut glyphs,
            &mut app.pending_gpu_thumbs,
            &mut app.pending_gpu_inspect_image,
        );
        let [left, right] = renderer
            .render_stereo_offscreen_rgba(480, 360, &eyes, &scene)
            .expect("stereo offscreen render");

        let bright_pixels = left
            .chunks_exact(4)
            .filter(|px| px[0] > 30 || px[1] > 45 || px[2] > 80)
            .count();
        assert!(
            bright_pixels > 4_000,
            "expected rich rendered spatial UI in {mode:?}, got only {bright_pixels} lit pixels"
        );

        let parallax_diffs = left
            .chunks_exact(4)
            .zip(right.chunks_exact(4))
            .filter(|(l, r)| l != r)
            .count();
        assert!(
            parallax_diffs > 2_000,
            "left and right stereo views must exhibit real 64mm IPD parallax in {mode:?} (diffs={parallax_diffs})"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn control_socket_executes_search_mkdir_view_and_undo() {
    let tmp = env::temp_dir().join(format!(
        "xr-files-ctl-test-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();
    let sock = tmp.join("control.sock");
    let work = tmp.join("workspace");
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("alpha.rs"), "fn main() {}\n").unwrap();
    fs::write(work.join("beta.txt"), "hello\n").unwrap();

    // Never replace an unrelated file, but recover the socket of a killed owner.
    fs::write(&sock, b"keep").unwrap();
    assert!(ControlServer::bind(&sock).is_err());
    assert_eq!(fs::read(&sock).unwrap(), b"keep");
    fs::remove_file(&sock).unwrap();
    drop(std::os::unix::net::UnixListener::bind(&sock).unwrap());
    let mut app = SpatialFilesApp::new(Some(work.clone()));
    let server = ControlServer::bind(&sock).unwrap();
    assert!(ControlServer::bind(&sock).is_err());

    // The real socket rejects the retired bare-command wire before any app mutation.
    {
        use std::{io::Write, os::unix::net::UnixStream};
        let mut stream = UnixStream::connect(&sock).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream.write_all(b"{\"op\":\"status\"}\n").unwrap();
        let rejected: xr_app_sdk::control::Reply<Value> =
            xr_app_sdk::control::read_reply(&stream).unwrap();
        assert!(!rejected.ok);
        assert!(rejected.error.unwrap().contains("xr-app-control.v1"));
    }

    // Spawn client thread sending commands while main thread pumps `poll_and_apply`
    let sock_client = sock.clone();
    let client = std::thread::spawn(move || {
        let r1: Value = serde_json::from_str(
            &control::send_raw_command(&sock_client, r#"{"op":"mkdir","name":"三维资产"}"#)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(r1["protocol"], "xr-app-control.v1");
        assert_eq!(r1["ok"], true);
        assert_eq!(r1["state"]["undo_depth"], 1);

        let r2: Value = serde_json::from_str(
            &control::send_raw_command(&sock_client, r#"{"op":"search","query":"alpha"}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(r2["ok"], true);
        assert_eq!(r2["state"]["visible_entries"], 1);

        let r3: Value = serde_json::from_str(
            &control::send_raw_command(&sock_client, r#"{"op":"set_view","view":"treemap3d"}"#)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(r3["ok"], true);
        assert_eq!(r3["state"]["view_mode"], "treemap3d");

        let r4: Value = serde_json::from_str(
            &control::send_raw_command(&sock_client, r#"{"op":"undo"}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(r4["ok"], true);
        assert_eq!(r4["state"]["undo_depth"], 0);

        let r5: Value = serde_json::from_str(
            &control::send_raw_command(&sock_client, r#"{"op":"quit"}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(r5["ok"], true);
    });

    let started = std::time::Instant::now();
    while !app.shutdown_requested() && !client.is_finished() {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "timed out waiting for control socket client"
        );
        server.poll_and_apply(&mut app).unwrap();
        std::thread::sleep(Duration::from_millis(5));
    }
    server.poll_and_apply(&mut app).unwrap();
    client.join().unwrap();
    assert!(
        !work.join("三维资产").exists(),
        "undo must remove created folder"
    );

    drop(server);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn windowless_ornaments_leave_outer_corners_transparent_in_wayland_argb8888() {
    let _gpu = GPU_TEST.lock().unwrap();
    let tmp = env::temp_dir().join(format!(
        "xr-files-wl-test-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(tmp.join("全景目录")).unwrap();
    fs::write(
        tmp.join("prism.obj"),
        "v 0 1 0\nv 1 0 0\nv 0 0 1\nv -1 0 0\nf 1 2 3\nf 1 3 4\n",
    )
    .unwrap();

    let mut app = SpatialFilesApp::new(Some(tmp.join("prism.obj")));
    app.set_embedded_panel(true);
    std::thread::sleep(Duration::from_millis(60));

    let mut renderer = window_renderer();
    let mut glyphs = GlyphAtlas::new();
    let (w, h) = (640u32, 300u32);
    let eye = SpatialFilesApp::embedded_eye(w, h);
    let scene = app.step_and_build_scene(&[eye, eye], &Default::default(), &mut glyphs);
    renderer.sync_textures(
        &mut glyphs,
        &mut app.pending_gpu_thumbs,
        &mut app.pending_gpu_inspect_image,
    );

    let argb = read_window(&mut renderer, w, h, eye, &scene);

    assert!(app.quick_look_open, "file launch opens Quick Look");
    assert!(
        !scene.solid_vertices.is_empty(),
        "Quick Look contains the actual OBJ mesh with no input beam"
    );
    for (x, y) in [(4, 4), (w - 5, 4), (4, h - 5), (w - 5, h - 5)] {
        assert_eq!(
            argb[((y * w + x) * 4 + 3) as usize],
            0,
            "outer corner {x},{y}"
        );
    }
    let mut stereo_eyes = [eye, eye];
    stereo_eyes[0].position[0] -= 0.032;
    stereo_eyes[1].position[0] += 0.032;
    let [left, right] = renderer
        .render_stereo_offscreen_rgba(w, h, &stereo_eyes, &scene)
        .unwrap();
    let differences = left
        .chunks_exact(4)
        .zip(right.chunks_exact(4))
        .filter(|(l, r)| l != r)
        .count();
    assert!(
        differences > 2_000,
        "Quick Look mesh and stage retain binocular parallax: {differences}"
    );
    if let Some(dir) = env::var_os("XR_FILES_TEST_CAPTURE_DIR") {
        fs::create_dir_all(&dir).unwrap();
        let rgba: Vec<u8> = argb
            .chunks_exact(4)
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect();
        image::save_buffer(
            std::path::Path::new(&dir).join("quick-look-argb.png"),
            &rgba,
            w,
            h,
            image::ColorType::Rgba8,
        )
        .unwrap();
        image::save_buffer(
            std::path::Path::new(&dir).join("quick-look-left.png"),
            &left,
            w,
            h,
            image::ColorType::Rgba8,
        )
        .unwrap();
        image::save_buffer(
            std::path::Path::new(&dir).join("quick-look-right.png"),
            &right,
            w,
            h,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    let mut transparent_px = 0usize;
    let mut visible_px = 0usize;
    for px in argb.chunks_exact(4) {
        let (b, g, r, a) = (px[0], px[1], px[2], px[3]);
        assert!(
            b <= a && g <= a && r <= a,
            "premultiplied Argb8888 invariant violated: B={b} G={g} R={r} A={a}"
        );
        if a == 0 {
            transparent_px += 1;
        } else {
            visible_px += 1;
        }
    }
    assert!(
        transparent_px > 2_000,
        "embedded panel must leave transparent margins/gap for HyperSpace sky & Dock (got {transparent_px})"
    );
    assert!(
        visible_px > 80_000,
        "embedded panel must render windowless shelf and central Quick Look (got {visible_px})"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn constrained_layout_renders_shelf_edit_pocket_wheel_and_rotated_model() {
    let _gpu = GPU_TEST.lock().unwrap();
    let tmp = env::temp_dir().join(format!("xr-files-layout-{}", std::process::id()));
    fs::create_dir_all(tmp.join("文档资料")).unwrap();
    fs::create_dir_all(tmp.join("项目资产")).unwrap();
    fs::write(
        tmp.join("场景脚本.rs"),
        "fn main() { println!(\"XR shelf\"); }\n",
    )
    .unwrap();
    fs::write(
        tmp.join("操作说明及一个很长很长的中文文件名称.txt"),
        "A / X 拨盘，Space 检视\n拖拽文件到暂存囊\n",
    )
    .unwrap();
    let model = tmp.join("水晶模型.obj");
    fs::write(&model, "v 0 1 0\nv 1 0 0\nv 0 0 1\nv -1 0 0\nv 0 0 -1\nv 0 -1 0\nf 1 2 3\nf 1 3 4\nf 1 4 5\nf 1 5 2\nf 6 3 2\nf 6 4 3\nf 6 5 4\nf 6 2 5\n").unwrap();
    let photo = image::RgbaImage::from_fn(600, 200, |x, y| {
        if x < 50 {
            image::Rgba([240, 50, 30, 255])
        } else if x >= 550 {
            image::Rgba([30, 80, 240, 255])
        } else {
            image::Rgba([(x / 3) as u8, 140 + (y / 3) as u8, 90, 255])
        }
    });
    photo.save(tmp.join("全景图.png")).unwrap();
    let mut app = SpatialFilesApp::new(Some(tmp.clone()));
    app.set_embedded_panel(true);
    let mut glyphs = GlyphAtlas::new();
    let mut renderer = window_renderer();
    let eye = SpatialFilesApp::embedded_eye(1600, 900);
    let no_hands = [HandControllerInput::default(); 2];
    // Seed asynchronous previews, then use the worker's actual textures.
    app.step_and_build_scene(&[eye; 2], &no_hands, &mut glyphs);
    std::thread::sleep(Duration::from_millis(120));
    let mut capture = |name: &str, app: &mut SpatialFilesApp, hands: &[HandControllerInput; 2]| {
        let scene = app.step_and_build_scene(&[eye; 2], hands, &mut glyphs);
        renderer.sync_textures(
            &mut glyphs,
            &mut app.pending_gpu_thumbs,
            &mut app.pending_gpu_inspect_image,
        );
        let argb = read_window(&mut renderer, 1600, 900, eye, &scene);
        assert!(argb
            .chunks_exact(4)
            .all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]));
        assert_eq!(argb[3], 0, "canvas corner remains transparent in {name}");
        if let Some(dir) = env::var_os("XR_FILES_TEST_CAPTURE_DIR") {
            fs::create_dir_all(&dir).unwrap();
            let rgba: Vec<_> = argb
                .chunks_exact(4)
                .flat_map(|p| [p[2], p[1], p[0], p[3]])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(format!("layout-{name}.png")),
                &rgba,
                1600,
                900,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
        scene
    };
    capture("shelf", &mut app, &no_hands);
    app.create_folder_named("可撤销新目录").unwrap();
    app.prompt_mode = Some(xr_files::app::PromptMode::Search);
    app.prompt_buffer = "一个很长的中文检索条件与更多文字测试边界".into();
    capture("edit-undo", &mut app, &no_hands);
    app.cancel_modals();
    let idx = app
        .all_entries
        .iter()
        .position(|e| e.path == model)
        .unwrap();
    app.select_single(idx);
    app.stash_selected();
    capture("pocket", &mut app, &no_hands);
    app.toggle_quick_look();
    std::thread::sleep(Duration::from_millis(120));
    for (i, rotation) in [[0.0, 0.0], [0.78, 0.61], [2.1, 1.3], [4.7, 3.8]]
        .into_iter()
        .enumerate()
    {
        app.holo_yaw_pitch = rotation;
        let scene = capture(&format!("model-{i}"), &mut app, &no_hands);
        assert!(!scene.solid_vertices.is_empty());
        // Project every model vertex onto the panel plane; title/footer are never occluded.
        for v in scene.solid_vertices {
            let x = v.pos[0] * 1.13 / -v.pos[2];
            let y = (v.pos[1] - 1.6) * 1.13 / -v.pos[2];
            assert!(
                x.abs() < 0.4 && (y - 0.01).abs() < 0.18,
                "model escaped reserved body: {x}, {y}"
            );
        }
    }
    app.cancel_modals();
    let target = [-0.396, 1.75, -1.24];
    let input = HandControllerInput {
        active: true,
        aim_origin: [0.0, 1.6, 0.0],
        aim_dir: vec3_normalize([target[0], target[1] - 1.6, target[2]]),
        secondary_pressed: true,
        ..Default::default()
    };
    capture("wheel", &mut app, &[input, HandControllerInput::default()]);
    assert!(app.status_snapshot().radial_menu_open);
    fs::remove_dir_all(tmp).unwrap();
}
