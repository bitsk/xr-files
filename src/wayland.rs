// SPDX-License-Identifier: GPL-3.0-or-later
//! Wayland desktop presentation using the native Vulkan WSI swapchain.

use crate::{
    app::{HandControllerInput, PromptMode, SpatialFilesApp, ViewMode},
    control::ControlServer,
    fs_ops::ClipboardOp,
    renderer::WgpuSpatialRenderer,
    spatial::{ray_from_window_ndc, Pose3D},
};
use anyhow::{ensure, Context, Result};
use std::{
    os::fd::AsRawFd,
    ptr::NonNull,
    time::{Duration, Instant},
};
use wayland_client::{
    delegate_noop,
    protocol::{wl_compositor, wl_keyboard, wl_pointer, wl_registry, wl_seat, wl_surface},
    Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum,
};
use wayland_protocols::wp::text_input::zv3::client::{
    zwp_text_input_manager_v3::ZwpTextInputManagerV3,
    zwp_text_input_v3::{self as text_input, ZwpTextInputV3},
};
use wayland_protocols::xdg::{
    decoration::zv1::client::{zxdg_decoration_manager_v1, zxdg_toplevel_decoration_v1},
    shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base},
};
use xr_app_sdk::text::GlyphAtlas;

const DEFAULT_WIDTH: u32 = 1600;
const DEFAULT_HEIGHT: u32 = 900;

const BTN_LEFT: u32 = 0x110;
const BTN_RIGHT: u32 = 0x111;
const BTN_MIDDLE: u32 = 0x112;
const BTN_SIDE: u32 = 0x113;
const BTN_EXTRA: u32 = 0x114;

#[derive(Default)]
struct TextEdit {
    before: u32,
    after: u32,
    commit: String,
    preedit: String,
}

enum Input {
    Key { code: u32, ctrl: bool, shift: bool },
    Edit(TextEdit),
    Leave,
}

#[derive(Default)]
struct Ime {
    manager: Option<ZwpTextInputManagerV3>,
    input: Option<ZwpTextInputV3>,
    focused: bool,
    field: Option<PromptMode>,
    surrounding: String,
    size: [u32; 2],
    composing: bool,
    serial: u32,
    defer_update: bool,
    pending: TextEdit,
}

impl Ime {
    fn sync(&mut self, app: &SpatialFilesApp, size: [u32; 2], external_change: bool) {
        let Some(input) = &self.input else { return };
        if !self.focused || self.defer_update {
            return;
        }
        // Typing without an explicit prompt starts a search.
        let field = app.prompt_mode.unwrap_or(PromptMode::Search);
        let cancelled = external_change && self.composing && app.preedit.is_empty();
        self.composing = !app.preedit.is_empty();
        let changed = self.field != Some(field) || cancelled;
        if changed {
            if self.field.is_some() {
                input.disable();
                input.commit();
                self.serial = self.serial.wrapping_add(1);
            }
            input.enable();
            input.set_content_type(
                text_input::ContentHint::None,
                text_input::ContentPurpose::Normal,
            );
            self.field = Some(field);
            self.pending = TextEdit::default();
        }
        let text = app.editing_text();
        let mut start = text.len().saturating_sub(4000);
        while !text.is_char_boundary(start) {
            start += 1;
        }
        let suffix = &text[start..];
        let resized = self.size != size;
        if changed || resized {
            let [x, y, w, h] = app.editor_rect(size[0], size[1]);
            input.set_cursor_rectangle(x, y, w, h);
            self.size = size;
        }
        let text_changed = self.surrounding != suffix;
        if changed || text_changed {
            if external_change {
                input.set_text_change_cause(text_input::ChangeCause::Other);
            }
            let end = suffix.len() as i32;
            input.set_surrounding_text(suffix.to_owned(), end, end);
            self.surrounding.clear();
            self.surrounding.push_str(suffix);
        }
        if changed || resized || text_changed {
            input.commit();
            self.serial = self.serial.wrapping_add(1);
        }
    }
}

struct WaylandState {
    compositor: Option<wl_compositor::WlCompositor>,
    dmabuf_feedback: bool,
    explicit_sync: bool,
    wm_base: Option<xdg_wm_base::XdgWmBase>,
    decoration_mgr: Option<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>,
    seat: Option<wl_seat::WlSeat>,
    pointer: Option<wl_pointer::WlPointer>,
    keyboard: Option<wl_keyboard::WlKeyboard>,

    surface: Option<wl_surface::WlSurface>,
    xdg_surface: Option<xdg_surface::XdgSurface>,
    toplevel: Option<xdg_toplevel::XdgToplevel>,
    decoration: Option<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1>,

    configured: bool,
    closed: bool,
    target_width: u32,
    target_height: u32,
    pending_cfg_size: Option<(u32, u32)>,
    needs_redraw: bool,

    pointer_inside: bool,
    cursor_px: [f32; 2],
    left_down: bool,
    right_down: bool,
    back_just_clicked: bool,
    scroll_stick_y: f32,
    ctrl_down: bool,
    shift_down: bool,
    ime: Ime,
    inputs: Vec<Input>,
}

impl WaylandState {
    fn new() -> Self {
        Self {
            compositor: None,
            dmabuf_feedback: false,
            explicit_sync: false,
            wm_base: None,
            decoration_mgr: None,
            seat: None,
            pointer: None,
            keyboard: None,
            surface: None,
            xdg_surface: None,
            toplevel: None,
            decoration: None,

            configured: false,
            closed: false,
            target_width: DEFAULT_WIDTH,
            target_height: DEFAULT_HEIGHT,
            pending_cfg_size: None,
            needs_redraw: true,
            pointer_inside: false,
            cursor_px: [DEFAULT_WIDTH as f32 * 0.5, DEFAULT_HEIGHT as f32 * 0.5],
            left_down: false,
            right_down: false,
            back_just_clicked: false,
            scroll_stick_y: 0.0,
            ctrl_down: false,
            shift_down: false,
            ime: Ime::default(),
            inputs: Vec::new(),
        }
    }

    fn bind_text_input(&mut self, qh: &QueueHandle<Self>) {
        if let (Some(manager), Some(seat)) = (&self.ime.manager, &self.seat) {
            self.ime.input = Some(manager.get_text_input(seat, qh, ()));
        } else {
            eprintln!("XR_FILES_IME_UNAVAILABLE: missing Wayland seat or text-input-v3 manager");
        }
    }

    fn apply_inputs(&mut self, app: &mut SpatialFilesApp) {
        self.needs_redraw |= !self.inputs.is_empty();
        let mut external_change = false;
        for event in self.inputs.drain(..) {
            match event {
                Input::Key { code, ctrl, shift } => {
                    apply_evdev_key(app, code, ctrl, shift);
                    external_change = true;
                }
                Input::Edit(edit) => {
                    app.edit_text(edit.before as usize, edit.after as usize, &edit.commit);
                    app.preedit = edit.preedit;
                }
                Input::Leave => app.preedit.clear(),
            }
        }
        self.ime.sync(
            app,
            [self.target_width, self.target_height],
            external_change,
        );
    }
}

pub fn run_wayland(
    app: &mut SpatialFilesApp,
    control: Option<&ControlServer>,
    max_seconds: Option<u64>,
) -> Result<()> {
    app.set_embedded_panel(true);

    let conn = Connection::connect_to_env().context("连接 Wayland 会话 (WAYLAND_DISPLAY) 失败")?;
    let mut event_queue: EventQueue<WaylandState> = conn.new_event_queue();
    let qh = event_queue.handle();

    let mut state = WaylandState::new();
    let _registry = conn.display().get_registry(&qh, ());
    event_queue.roundtrip(&mut state)?;
    state.bind_text_input(&qh);

    let compositor = state
        .compositor
        .clone()
        .context("Wayland 合成器缺少 wl_compositor")?;
    ensure!(
        state.dmabuf_feedback && state.explicit_sync,
        "Wayland compositor must offer DMA-BUF feedback and DRM syncobj timelines"
    );
    let wm_base = state
        .wm_base
        .clone()
        .context("Wayland 合成器缺少 xdg_wm_base")?;

    let surface = compositor.create_surface(&qh, ());
    let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
    let toplevel = xdg_surface.get_toplevel(&qh, ());
    toplevel.set_app_id("org.openkylin.XRFiles".into());
    toplevel.set_title("空间文件".into());
    toplevel.set_min_size(720, 440);

    if let Some(ref mgr) = state.decoration_mgr {
        let dec = mgr.get_toplevel_decoration(&toplevel, &qh, ());
        dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        state.decoration = Some(dec);
    }

    // Standard `xdg_shell` handshake: commit empty surface first, wait for `Configure`.
    surface.commit();
    state.surface = Some(surface);
    state.xdg_surface = Some(xdg_surface);
    state.toplevel = Some(toplevel);

    for _ in 0..8 {
        event_queue.roundtrip(&mut state)?;
        if state.configured {
            break;
        }
    }
    ensure!(
        state.configured,
        "Wayland xdg_surface 未完成初始 Configure 握手"
    );

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    // libwayland owns both handles. The connection and the surface stay alive until the
    // wgpu surface is dropped, including early returns and compositor resize.
    let wl_surface = state
        .surface
        .as_ref()
        .context("missing xdg surface")?
        .clone();
    let display_handle = wgpu::rwh::WaylandDisplayHandle::new(
        NonNull::new(conn.backend().display_ptr().cast()).context("invalid wl_display")?,
    );
    let window_handle = wgpu::rwh::WaylandWindowHandle::new(
        NonNull::new(wl_surface.id().as_ptr().cast()).context("invalid wl_surface")?,
    );
    let target = unsafe {
        instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: display_handle.into(),
            raw_window_handle: window_handle.into(),
        })
    }?;
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: Some(&target),
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .context("no Vulkan presentation adapter")?;
    ensure!(
        adapter.get_info().device_type != wgpu::DeviceType::Cpu,
        "desktop DMA-BUF needs a hardware Vulkan adapter"
    );
    let caps = target.get_capabilities(&adapter);
    eprintln!(
        "XR_FILES_WSI adapter={:?} formats={:?} alpha_modes={:?}",
        adapter.get_info().name,
        caps.formats,
        caps.alpha_modes
    );
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f.remove_srgb_suffix(),
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
            )
        })
        .context("Wayland Vulkan swapchain has no BGRA/RGBA format")?;
    // Store encoded premultiplied bytes through a linear UNORM view, even if
    // Vulkan exposes this swapchain format through its sRGB variant.
    let view_format = format.remove_srgb_suffix();
    ensure!(
        caps.alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PreMultiplied),
        "Wayland Vulkan swapchain does not support premultiplied alpha"
    );
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))?;
    let mut config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: state.target_width,
        height: state.target_height,
        present_mode: wgpu::PresentMode::Fifo,
        alpha_mode: wgpu::CompositeAlphaMode::PreMultiplied,
        view_formats: if view_format == format {
            vec![]
        } else {
            vec![view_format]
        },
        desired_maximum_frame_latency: 2,
    };
    target.configure(&device, &config);
    let mut renderer = WgpuSpatialRenderer::new(device, queue, view_format, true)?;
    let mut glyphs = GlyphAtlas::new();
    let deadline = max_seconds
        .filter(|&s| s > 0)
        .map(|s| Instant::now() + Duration::from_secs(s));

    let mut feedback = crate::desktop_feedback::DesktopFeedback::connect()?;
    let preview_fd = app.previewer.wake.enable()?;
    let control_fd = control
        .map(|ctl| ctl.wake.enable())
        .transpose()?
        .unwrap_or(-1);

    while !state.closed && !app.shutdown_requested() {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }

        if let Some(ctl) = control {
            state.needs_redraw |= ctl.poll_and_apply(app)?;
        }
        if app.shutdown_requested() {
            break;
        }

        // Wait for input, worker completion or the duration limit while the window is still.
        conn.flush()?;
        if let Some(guard) = conn.prepare_read() {
            let poll_ms = if state.needs_redraw || app.has_active_animation() {
                0
            } else {
                deadline.map_or(-1, |dl| {
                    dl.saturating_duration_since(Instant::now())
                        .as_millis()
                        .min(i32::MAX as u128) as i32
                })
            };
            let mut fds = [guard.connection_fd().as_raw_fd(), preview_fd, control_fd].map(|fd| {
                libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                }
            });
            let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as _, poll_ms) };
            if ready < 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error.into());
            }
            if fds[0].revents != 0 {
                guard.read()?;
            }
            if fds[1].revents != 0 {
                app.previewer.wake.drain();
                state.needs_redraw = true;
            }
            if fds[2].revents != 0 {
                if let Some(ctl) = control {
                    ctl.wake.drain();
                    state.needs_redraw |= ctl.poll_and_apply(app)?;
                }
            }
        }
        event_queue.dispatch_pending(&mut state)?;

        if state.closed || app.shutdown_requested() {
            break;
        }

        state.apply_inputs(app);

        if (config.width, config.height) != (state.target_width, state.target_height) {
            config.width = state.target_width;
            config.height = state.target_height;
            target.configure(&renderer.device, &config);
            state.needs_redraw = true;
        }

        if state.needs_redraw || app.has_active_animation() {
            let w = state.target_width;
            let h = state.target_height;
            let eye = SpatialFilesApp::embedded_eye(w, h);

            let hand0 = if state.pointer_inside
                || state.left_down
                || state.right_down
                || state.back_just_clicked
                || state.scroll_stick_y.abs() > 0.01
            {
                let ndc_x = (state.cursor_px[0] / w.max(1) as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - (state.cursor_px[1] / h.max(1) as f32) * 2.0;
                let (ray_orig, ray_dir) = ray_from_window_ndc(&eye, ndc_x, ndc_y);
                HandControllerInput {
                    active: true,
                    grip_pose: Pose3D {
                        position: [0.0, 1.40, 0.0],
                        orientation: [0.0, 0.0, 0.0, 1.0],
                    },
                    aim_origin: ray_orig,
                    aim_dir: ray_dir,
                    trigger_pressed: state.left_down,
                    squeeze_pressed: false,
                    secondary_pressed: state.right_down,
                    back_just_pressed: std::mem::replace(&mut state.back_just_clicked, false),
                    thumb_click_just_pressed: false,
                    stick: [0.0, std::mem::replace(&mut state.scroll_stick_y, 0.0)],
                }
            } else {
                HandControllerInput::default()
            };

            let hands = [hand0, HandControllerInput::default()];
            let eyes = [eye, eye];
            let scene = app.step_and_build_scene(&eyes, &hands, &mut glyphs);
            // A pointer action may have changed the active editor.
            state.ime.sync(app, [w, h], true);
            feedback.emit(app.take_haptics())?;

            renderer.sync_textures(
                &mut glyphs,
                &mut app.pending_gpu_thumbs,
                &mut app.pending_gpu_inspect_image,
            );

            let frame = target
                .get_current_texture()
                .context("acquire Vulkan Wayland swapchain image")?;
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
                format: Some(view_format),
                ..Default::default()
            });
            renderer.render_views(&[(&view, w, h, eye)], &scene, 0.);
            state
                .xdg_surface
                .as_ref()
                .unwrap()
                .set_window_geometry(0, 0, w as i32, h as i32);
            frame.present();
            conn.flush()?;

            app.submitted_frames += 1;
            state.needs_redraw = false;
            if app.has_active_animation() {
                std::thread::sleep(Duration::from_millis(16));
            }
        }
    }

    drop(target);
    if let Some(input) = state.ime.input.take() {
        input.destroy();
    }
    if let Some(s) = state.surface.take() {
        s.attach(None, 0, 0);
        s.commit();
    }
    conn.flush()?;
    Ok(())
}

fn apply_evdev_key(app: &mut SpatialFilesApp, key: u32, ctrl: bool, shift: bool) {
    if ctrl {
        match key {
            46 => {
                app.copy_selected_to_clipboard(ClipboardOp::Copy);
                return;
            } // C
            45 => {
                app.copy_selected_to_clipboard(ClipboardOp::Cut);
                return;
            } // X
            47 => {
                let _ = app.paste_clipboard_here();
                return;
            } // V
            44 => {
                let _ = app.undo_last();
                return;
            } // Z
            49 => {
                let _ = app.create_folder_named("新建文件夹");
                return;
            } // N
            35 => {
                app.show_hidden = !app.show_hidden;
                app.reload_directory();
                return;
            } // H
            16 => {
                app.request_shutdown();
                return;
            } // Q
            _ => {}
        }
    }

    match key {
        1 => app.navigate_back(),                                   // KEY_ESC
        14 => app.handle_backspace(),                               // KEY_BACKSPACE
        57 if app.prompt_mode.is_none() => app.toggle_quick_look(), // Space
        15 => {
            let next = match app.view_mode {
                ViewMode::Workbench => ViewMode::Treemap3D,
                ViewMode::Treemap3D => ViewMode::Workbench,
            };
            app.set_view_mode(next);
        } // KEY_TAB
        28 | 96 => app.commit_prompt(),                             // KEY_ENTER / KPENTER
        60 => {
            if app.primary_selected.is_some() {
                app.start_prompt(PromptMode::Rename);
            }
        } // KEY_F2
        104 => app.step_page(-1),                                   // KEY_PAGEUP
        109 => app.step_page(1),                                    // KEY_PAGEDOWN
        111 if app.prompt_mode.is_none() && app.preedit.is_empty() => {
            let _ = app.trash_or_restore_selected();
        } // KEY_DELETE
        _ => {
            if let Some(ch) = evdev_to_ascii(key, shift) {
                let mut buf = [0u8; 4];
                app.handle_key_text(ch.encode_utf8(&mut buf));
            }
        }
    }
}

fn evdev_to_ascii(key: u32, shift: bool) -> Option<char> {
    let base = match key {
        2 => ('1', '!'),
        3 => ('2', '@'),
        4 => ('3', '#'),
        5 => ('4', '$'),
        6 => ('5', '%'),
        7 => ('6', '^'),
        8 => ('7', '&'),
        9 => ('8', '*'),
        10 => ('9', '('),
        11 => ('0', ')'),
        12 => ('-', '_'),
        13 => ('=', '+'),
        16 => ('q', 'Q'),
        17 => ('w', 'W'),
        18 => ('e', 'E'),
        19 => ('r', 'R'),
        20 => ('t', 'T'),
        21 => ('y', 'Y'),
        22 => ('u', 'U'),
        23 => ('i', 'I'),
        24 => ('o', 'O'),
        25 => ('p', 'P'),
        30 => ('a', 'A'),
        31 => ('s', 'S'),
        32 => ('d', 'D'),
        33 => ('f', 'F'),
        34 => ('g', 'G'),
        35 => ('h', 'H'),
        36 => ('j', 'J'),
        37 => ('k', 'K'),
        38 => ('l', 'L'),
        44 => ('z', 'Z'),
        45 => ('x', 'X'),
        46 => ('c', 'C'),
        47 => ('v', 'V'),
        48 => ('b', 'B'),
        49 => ('n', 'N'),
        50 => ('m', 'M'),
        52 => ('.', '>'),
        53 => ('/', '?'),
        57 => (' ', ' '),
        _ => return None,
    };
    Some(if shift { base.1 } else { base.0 })
}

impl Dispatch<wl_registry::WlRegistry, ()> for WaylandState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                }
                "zwp_linux_dmabuf_v1" => state.dmabuf_feedback = version >= 4,
                "wp_linux_drm_syncobj_manager_v1" => state.explicit_sync = true,
                "xdg_wm_base" => {
                    state.wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                }
                "zxdg_decoration_manager_v1" => {
                    state.decoration_mgr = Some(registry.bind(name, version.min(1), qh, ()));
                }
                "wl_seat" => {
                    let seat: wl_seat::WlSeat = registry.bind(name, version.min(8), qh, ());
                    state.seat = Some(seat);
                }
                "zwp_text_input_manager_v3" => {
                    state.ime.manager = Some(registry.bind(name, 1, qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for WaylandState {
    fn event(
        _: &mut Self,
        wm_base: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for WaylandState {
    fn event(
        state: &mut Self,
        xdg_surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg_surface.ack_configure(serial);
            if let Some((w, h)) = state.pending_cfg_size.take() {
                // `xr-window-server` sends a generic `(800, 600)` placeholder on the initial
                // bufferless configure before adopting the client's committed widescreen SHM size;
                // honor explicit resizes after initial map (or non-placeholder initial sizes).
                if w > 0 && h > 0 && (state.configured || (w, h) != (800, 600)) {
                    state.target_width = w.clamp(480, 4096);
                    state.target_height = h.clamp(320, 4096);
                }
            }
            state.configured = true;
            state.needs_redraw = true;
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure { width, height, .. } => {
                if width > 0 && height > 0 {
                    state.pending_cfg_size = Some((width as u32, height as u32));
                }
            }
            xdg_toplevel::Event::Close => {
                state.closed = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for WaylandState {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
            if caps.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                surface_x,
                surface_y,
                ..
            } => {
                state.pointer_inside = true;
                state.cursor_px = [surface_x as f32, surface_y as f32];
                state.needs_redraw = true;
            }
            wl_pointer::Event::Leave { .. } => {
                state.pointer_inside = false;
                state.left_down = false;
                state.right_down = false;
                state.needs_redraw = true;
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.pointer_inside = true;
                state.cursor_px = [surface_x as f32, surface_y as f32];
                state.needs_redraw = true;
            }
            wl_pointer::Event::Button {
                button,
                state: WEnum::Value(btn_state),
                ..
            } => {
                let down = btn_state == wl_pointer::ButtonState::Pressed;
                match button {
                    BTN_LEFT => state.left_down = down,
                    BTN_RIGHT | BTN_MIDDLE => state.right_down = down,
                    BTN_SIDE | BTN_EXTRA => {
                        if down {
                            state.back_just_clicked = true;
                        }
                    }
                    _ => {}
                }
                state.needs_redraw = true;
            }
            wl_pointer::Event::Axis {
                axis: WEnum::Value(wl_pointer::Axis::VerticalScroll),
                value,
                ..
            } => {
                if value.abs() > 0.2 {
                    state.scroll_stick_y = -(value.signum() as f32) * 0.85;
                    state.needs_redraw = true;
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Key {
                key,
                state: WEnum::Value(kstate),
                ..
            } => {
                let down = kstate == wl_keyboard::KeyState::Pressed;
                match key {
                    29 | 97 => state.ctrl_down = down,
                    42 | 54 => state.shift_down = down,
                    _ if down => state.inputs.push(Input::Key {
                        code: key,
                        ctrl: state.ctrl_down,
                        shift: state.shift_down,
                    }),
                    _ => {}
                }
            }
            wl_keyboard::Event::Modifiers { mods_depressed, .. } => {
                state.shift_down = (mods_depressed & 1) != 0;
                state.ctrl_down = (mods_depressed & 4) != 0;
            }
            wl_keyboard::Event::Leave { .. } => {
                state.ctrl_down = false;
                state.shift_down = false;
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwpTextInputV3, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &ZwpTextInputV3,
        event: text_input::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        state.text_event(event);
    }
}

impl WaylandState {
    fn text_event(&mut self, event: text_input::Event) {
        use text_input::Event;
        let ime = &mut self.ime;
        match event {
            Event::Enter { surface } => {
                ime.focused = self.surface.as_ref() == Some(&surface);
                ime.field = None;
                ime.defer_update = false;
            }
            Event::Leave { .. } => {
                ime.focused = false;
                ime.pending = TextEdit::default();
                self.inputs.push(Input::Leave);
            }
            _ if !ime.focused => {}
            Event::CommitString { text } => {
                ime.pending.commit = text.unwrap_or_else(String::new);
            }
            Event::PreeditString {
                text, cursor_end, ..
            } => {
                let mut preview = text.unwrap_or_else(String::new);
                let cursor = cursor_end as usize;
                if !preview.is_empty() && preview.is_char_boundary(cursor) {
                    preview.insert(cursor, '│');
                }
                ime.pending.preedit = preview;
            }
            Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => {
                ime.pending.before = before_length;
                ime.pending.after = after_length;
            }
            Event::Done { serial } => {
                ime.defer_update = serial != ime.serial;
                self.inputs
                    .push(Input::Edit(std::mem::take(&mut ime.pending)));
            }
            _ => {}
        }
    }
}

delegate_noop!(WaylandState: ignore ZwpTextInputManagerV3);

impl Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1,
        _: zxdg_toplevel_decoration_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(WaylandState: ignore wl_compositor::WlCompositor);
delegate_noop!(WaylandState: ignore wl_surface::WlSurface);
delegate_noop!(WaylandState: ignore zxdg_decoration_manager_v1::ZxdgDecorationManagerV1);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::xrui_tests::Fixture;
    use text_input::Event;

    #[test]
    fn compose_search_then_rename_in_keyboard_order() {
        let fixture = Fixture::new();
        std::fs::write(fixture.0.join("文档旧"), "original").unwrap();
        let mut app = fixture.app();
        let mut state = WaylandState::new();
        state.ime.focused = true;
        state.text_event(Event::PreeditString {
            text: Some("wen".into()),
            cursor_begin: 3,
            cursor_end: 3,
        });
        state.apply_inputs(&mut app);
        assert!(app.preedit.is_empty());
        state.text_event(Event::Done { serial: 0 });
        state.apply_inputs(&mut app);
        assert_eq!(app.preedit, "wen│");
        assert!(app.search_query.is_empty());
        state.text_event(Event::CommitString {
            text: Some("文件".into()),
        });
        state.text_event(Event::Done { serial: 0 });
        state.inputs.push(Input::Key {
            code: 14,
            ctrl: false,
            shift: false,
        });
        state.text_event(Event::CommitString {
            text: Some("档".into()),
        });
        state.text_event(Event::Done { serial: 0 });
        state.apply_inputs(&mut app);
        assert_eq!(app.search_query, "文档");
        assert!(app.preedit.is_empty());

        apply_evdev_key(&mut app, 60, false, false);
        state.text_event(Event::DeleteSurroundingText {
            before_length: 3,
            after_length: 0,
        });
        state.text_event(Event::CommitString {
            text: Some("新版".into()),
        });
        state.text_event(Event::Done { serial: 0 });
        state.apply_inputs(&mut app);
        assert_eq!(app.prompt_buffer, "文档新版");
        assert_eq!(app.search_query, "文档");
        app.commit_prompt();
        assert_eq!(
            std::fs::read_to_string(fixture.0.join("文档新版")).unwrap(),
            "original"
        );
    }

    #[test]
    fn composition_cannot_commit_a_folder_or_split_a_utf8_character() {
        let fixture = Fixture::new();
        let mut app = fixture.app();
        app.start_prompt(PromptMode::NewFolder);
        app.preedit = "mu│".into();
        app.commit_prompt();
        assert_eq!(app.prompt_mode, Some(PromptMode::NewFolder));
        assert!(!fixture.0.join("新建文件夹").exists());
        app.preedit.clear();
        app.edit_text(1, 0, "录");
        assert_eq!(app.prompt_buffer, "新建文件夹");
        app.edit_text(9, 0, "目录");
        assert_eq!(app.prompt_buffer, "新建目录");
        app.commit_prompt();
        assert!(fixture.0.join("新建目录").is_dir());
    }
}
