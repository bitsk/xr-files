# 空间文件 (xr-files)

openKylin XR 的原生三维空间文件管理器，用于替代传统 2D 平面文件管理器（如 Peony）。基于 **Rust + wgpu (Vulkan / WGSL) + 跨架构硬件 SIMD** 构建，**默认作为空间桌面窗口与 HyperSpace (`xr-shell` + `xr-window-server`) 共存**——保留晴空全景背景、三岛式空间 Dock 栏与其他应用窗口，并直接复用 HyperSpace 统一的空间拖动、双柄/边角缩放、柱面弯折（`curve`）、最小化与关闭交互；同时保留显式 `--xr` 独立 OpenXR 双目会话与 `--headless` 离屏校验模式。

## 核心架构与空间特性

1. **透明空间挂件与六卡货架**
   - 默认 1600×900 预乘透明 Wayland 画布，六枚 72mm 导航球、独立路径/搜索胶囊、3×2 张 360×265mm 磁贴和弹簧翻页。主标题 33mm（设计距离 1.24m 处 26.6 dmm），独立热区至少 68mm。
   - 顶栏、编辑按钮、暂存囊操作和 Quick Look 标题/内容/操作行使用统一的米制保留区域。文本按实际字形居中并严格省略，内嵌按钮限制浮起距离；检视徽标只在悬停或选中时出现。图片按原比例完整显示，模型按旋转包围球预留透视边界，模态面板遮挡后方内容。
   - 256² 图标与卡片缩略图、512² Quick Look 纹理、最高 96px 字形光栅及 SIMD mipmap。没有整窗底板、Hero 横幅或常驻右栏；文件夹悬停异步展开最多三张扇形子项预览。
   - 3D 体积星图保留为按需切换视图。HyperSpace 为本应用取消矩形外沿和阴影，继续提供统一拖拽、缩放、弯折、最小化与关闭。

2. **跨平台硬件 SIMD 加速 (`crates/xr-app-sdk/src/simd.rs`)**
   - 自动按目标架构启用 `x86_64` **AVX2 / SSE2**、`aarch64` **NEON**，并提供 `riscv64` 精确标量回退：
     - **SoA 三维射线包围盒批量求交 (`SoaAabbBatch`)**：8 路/4 路并行求交，内置 `3.2°` 远场动态热区容差，并严格遵循 `AUDIT-01` 同平面真实几何命中绝对优先于扩展热区。
     - **SIMD 大小写折叠子串与边界模糊匹配**：极速过滤与排序海量目录条目。
     - **SIMD 图像 2×2 Box 降采样与预乘 Alpha 转换**：在 CPU 侧无损生成缩略图与 CJK 字形图集的完整 Mipmap 链，配合 GPU 线性三线性与各向异性采样消除转头高频闪烁。
     - **SIMD 字节流扫描与香农信息熵**：并行统计换行符、NUL 二进制特征与 4 路展开直方图熵值。

3. **完整文件管理闭环与 6DoF 双手交互**
   - 支持新建文件夹、重命名、多选、复制/剪切/粘贴（自动防覆盖命名）、符合 FreeDesktop Trash 1.0 标准的回收站移入与原位还原，以及全操作可逆撤销栈（`Undo`）。
   - 双手射线、施密特阈值（扳机 0.65/0.35、抓握 0.60/0.35）、120ms / 2.4° 按下目标锁、直接几何命中优先和 28mm 磁吸浮起。
   - A/X（桌面右键）按住呼出六扇区轮盘，手腕偏转后松开即执行；中心短按驻留后可逐项点击。扳机/捏合静止长按 340ms 使用同一轮盘，中心与 B/Y / Esc 安全取消；排序扇区持续按住 700ms 切换隐藏项。
   - 文件卡片拖入左下暂存囊，可跨多个目录积累路径引用；切换目标目录后拖出暂存囊或使用投放操作，一次移动并可整体撤销。清空暂存仅移除引用。
   - 检视徽标、径向轮盘、Space 或以文件路径启动均打开中央 Quick Look。图片/视频海报、十行文本/二进制摘要与 OBJ/STL/GLB 全息模型按需展示；按住舞台拖动可连续旋转模型。Space、B/Y、Esc、关闭球或空白遮罩返回货架。
   - 桌面控件的悬停/长按反馈通过 Shell 的 `ApplicationFeedback` 转交最近操作该窗口的手柄；鼠标与光学手势不会触发手柄震动。主键与抓握反馈仍由 Shell 统一处理，独立 OpenXR 模式直接使用 haptic action。
   - 空白横拖 90mm、摇杆/滚轮和页码左右半区均可翻页。保留 Ctrl+C/X/V/Z/A、F2、Delete 等键盘文件操作。


## 构建、测试与打包

在 Lumen 的 `lumen/l2-app-dmabuf` 外部工作树构建。应用共享库来自本工作区的 `crates/xr-app-sdk`。`xr-protocols` 和 `xr-component-ipc` 分别来自相邻 `../xr-shell/protocols` 和 `../xr-shell/component-ipc`，使用 Lumen `ROADMAP.json` 锁定的 `lumen/l1-convergence` 提交。窗口着色器使用 WGSL，字形使用纯 Rust 的 `ab_glyph`。

按 `openkylin-xr-1.0-lumen/prototypes/README.md` 准备统一的 vendor 快照，将 `LUMEN_BUILD_ROOT` 指向源码树外的持久磁盘构建目录。在 xr-files 工作树执行

```sh
: "${LUMEN_BUILD_ROOT:?请设置磁盘构建目录}"
export CARGO_HOME="$LUMEN_BUILD_ROOT/cargo-home"
export CARGO_TARGET_DIR="$LUMEN_BUILD_ROOT/target"
export RUSTFLAGS="-D warnings"
cargo --config "$LUMEN_BUILD_ROOT/vendor.toml" test --workspace --offline --locked
```

ARM64 产物还需锁定的目标 sysroot、Wayland 开发库和交叉链接器。装载该交叉环境后执行

```sh
cargo --config "$LUMEN_BUILD_ROOT/vendor.toml" build --workspace --offline --locked --release --target aarch64-unknown-linux-gnu
```

通过 `xr-image-tools` 打包时，使用包含本次应用和协议提交的 Lumen 组件锁，输出到 `$LUMEN_BUILD_ROOT` 下的包目录，并传入 `XR_CARGO_TARGET_DIR="$CARGO_TARGET_DIR"`。

测试包含径向拨盘/长按取消、防抖锁、跨目录暂存投放与撤销、异步目录透视、模型手腕旋转、热区/字号、真实离屏双目视差，以及 Argb8888 四角透明和全帧预乘不变量。可设置 `XR_FILES_TEST_CAPTURE_DIR` 导出 GPU 测试图；这些离屏结果不代替实机扫描输出或佩戴验收。

## 运行与智能控制接口 v1

```sh
xr-files                          # 默认与 HyperSpace 空间桌面 (xr-wayland) 或桌面窗口共存
xr-files --window ~/Documents     # 强制以空间桌面共存面板模式运行 (Wayland 会话中使用 Vulkan WSI 预乘透明交换链)
xr-files --xr ~/Documents         # 显式以独立前景 OpenXR 双目立体会话运行 (含 BLEND_TEXTURE_SOURCE_ALPHA)
xr-files --treemap ~              # 启动时直接进入 3D 体积星图视图
xr-files --headless --capture-dir "$LUMEN_BUILD_ROOT/xr-files-cap"
```

运行期间提供本地控制 socket `$XDG_RUNTIME_DIR/xr-files/control.sock`（权限 `0600`）：

```sh
xr-files ctl '{"op":"status"}'
xr-files ctl '{"op":"search","query":"openkylin"}'
xr-files ctl '{"op":"set_view","view":"treemap3d"}'
xr-files ctl '{"op":"mkdir","name":"空间工作区"}'
xr-files ctl '{"op":"undo"}'
xr-files ctl '{"op":"quit"}'
```

Lumen L2 应用生产者分支将 SIMD 批量射线求交、预乘 RGBA Mipmap、字形图集和六扇区轮盘几何集中到工作区的 [`xr-app-sdk`](crates/xr-app-sdk)。应用直接消费该 crate，原 `src/simd.rs` 与 `src/text.rs` 已移除；轮盘绘制与命中使用同一份扇区定义。

控制 socket 统一使用 `xr-app-control.v1`，仅接收有界、换行结束的 JSON envelope：

```json
{"protocol":"xr-app-control.v1","id":"request-1","command":{"op":"status"}}
```

CLI 接收上面的简短应用命令并包装为此 envelope。回复保留同一 `protocol` 和 `id`，使用 `ok` 加 `state` 或 `error` 表达结果。共享 Rust 类型和唯一的消息边界解析位于 `xr-app-sdk::control`；控制端点绑定、传输和执行错误会向调用方返回。

## 空间桌面窗口的提交与输入

在同一 XDG 会话设置 `WAYLAND_DISPLAY` 并启动 `xr-files --window`。应用创建 xdg-toplevel，要求窗口服务提供 `zwp_linux_dmabuf_v1` v4 的格式反馈及 `wp_linux_drm_syncobj_manager_v1`。wgpu 使用 Vulkan 将预乘 RGBA/BGRA 直接绘入交换链图像。Mesa Wayland WSI 根据合成器反馈选择格式与 modifier，导出 DMA-BUF，并提交真实 acquire/release timeline 点。窗口服务转发给合成器采样，GPU 归还缓冲后才能复用。缺少所需协议、格式或预乘透明能力会报错。

桌面窗口接收该 Wayland seat 的 `wl_pointer` 和 `wl_keyboard` 事件。空间桌面负责射线命中、抓握移窗和缩放，并将指针坐标、按键和滚轮交给应用。触觉请求经同一 `XDG_RUNTIME_DIR` 下的 `xr-desktop/shell.sock` 送回 Shell。独立 OpenXR 会话直接读取手柄动作，可用 `--xr` 显式启动。
