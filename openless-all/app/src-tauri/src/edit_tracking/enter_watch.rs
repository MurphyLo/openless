#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_variables))]
//! 追踪期内临时监听 Enter 键。
//!
//! 为什么需要它：终端和聊天软件里，Enter 是最主要的「提交」信号，而 1 秒一次的
//! 轮询会漏掉「改完立刻回车」——回车之后输入框已经被清空或被命令输出覆盖，再去
//! 读 AX 就晚了。
//!
//! 为什么不复用 `hotkey.rs` 的常驻 tap：那个 tap 是热键通路的关键路径，改它的
//! 事件掩码和回调分发有回归风险，收益不成比例。这里开一个**仅在追踪期存活**的
//! 独立 tap，用完立刻拆掉，空闲时零开销。
//!
//! 关键约束：用 listen-only 选项，只观察不改写事件流。绝不能吞掉或延迟用户的
//! 回车——那会直接毁掉打字体验。

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// 追踪期的 Enter 监听句柄。`Drop` 时自动拆除 tap。
pub struct EnterWatcher {
    #[cfg(target_os = "macos")]
    handles: Arc<macos::ShutdownHandles>,
}

impl EnterWatcher {
    /// 启动监听。用户按下 Enter（主键盘或小键盘）时把 `flag` 置为 true。
    ///
    /// 返回 `None` 表示没装上（无辅助功能权限 / 非 macOS）。调用方应当继续追踪
    /// ——只是少了一个触发信号，超时和焦点切换仍然有效。
    #[cfg(target_os = "macos")]
    pub fn start(flag: Arc<AtomicBool>) -> Option<Self> {
        macos::start(flag).map(|handles| Self { handles })
    }

    #[cfg(not(target_os = "macos"))]
    pub fn start(_flag: Arc<AtomicBool>) -> Option<Self> {
        None
    }
}

impl Drop for EnterWatcher {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        macos::stop(&self.handles);
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    #[repr(C)]
    struct OpaqueCfMachPort(c_void);
    type CfMachPortRef = *mut OpaqueCfMachPort;

    #[repr(C)]
    struct OpaqueCfRunLoop(c_void);
    type CfRunLoopRef = *mut OpaqueCfRunLoop;

    #[repr(C)]
    struct OpaqueCfRunLoopSource(c_void);
    type CfRunLoopSourceRef = *mut OpaqueCfRunLoopSource;

    #[repr(C)]
    struct OpaqueCgEvent(c_void);
    type CgEventRef = *mut OpaqueCgEvent;

    type CfStringRef = *const c_void;
    type CfAllocatorRef = *const c_void;
    type CgEventMask = u64;
    type CgEventType = u32;
    type CgEventTapLocation = u32;
    type CgEventTapPlacement = u32;
    type CgEventTapOptions = u32;
    type CgEventField = u32;

    const SESSION_EVENT_TAP: CgEventTapLocation = 1;
    const HEAD_INSERT: CgEventTapPlacement = 0;
    /// kCGEventTapOptionListenOnly —— 只读，事件不经过我们就直达目标 app。
    const TAP_OPTION_LISTEN_ONLY: CgEventTapOptions = 1;

    const KEY_DOWN: CgEventType = 10;
    const TAP_DISABLED_BY_TIMEOUT: CgEventType = 0xFFFF_FFFE;
    const TAP_DISABLED_BY_USER_INPUT: CgEventType = 0xFFFF_FFFF;

    const KEYBOARD_EVENT_KEYCODE: CgEventField = 9;
    /// kVK_Return / kVK_ANSI_KeypadEnter
    const KEY_RETURN: i64 = 36;
    const KEY_KEYPAD_ENTER: i64 = 76;

    type CgEventTapCallBack = extern "C" fn(
        proxy: *mut c_void,
        event_type: CgEventType,
        event: CgEventRef,
        user_info: *mut c_void,
    ) -> CgEventRef;

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventTapCreate(
            tap: CgEventTapLocation,
            place: CgEventTapPlacement,
            options: CgEventTapOptions,
            events_of_interest: CgEventMask,
            callback: CgEventTapCallBack,
            user_info: *mut c_void,
        ) -> CfMachPortRef;
        fn CGEventTapEnable(tap: CfMachPortRef, enable: bool);
        fn CGEventGetIntegerValueField(event: CgEventRef, field: CgEventField) -> i64;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFMachPortCreateRunLoopSource(
            allocator: CfAllocatorRef,
            port: CfMachPortRef,
            order: isize,
        ) -> CfRunLoopSourceRef;
        fn CFRunLoopGetCurrent() -> CfRunLoopRef;
        fn CFRunLoopAddSource(rl: CfRunLoopRef, source: CfRunLoopSourceRef, mode: CfStringRef);
        fn CFRunLoopRun();
        fn CFRunLoopStop(rl: CfRunLoopRef);
        static kCFRunLoopCommonModes: CfStringRef;
    }

    /// tap / runloop 引用。跨线程只做 `CGEventTapEnable` 和 `CFRunLoopStop`，
    /// Apple 文档说明这两个可从任意线程调用。
    pub struct ShutdownHandles {
        tap: Mutex<Option<CfMachPortRef>>,
        runloop: Mutex<Option<CfRunLoopRef>>,
    }

    unsafe impl Send for ShutdownHandles {}
    unsafe impl Sync for ShutdownHandles {}

    struct CallbackContext {
        flag: Arc<AtomicBool>,
        handles: Arc<ShutdownHandles>,
    }

    unsafe impl Send for CallbackContext {}
    unsafe impl Sync for CallbackContext {}

    pub fn start(flag: Arc<AtomicBool>) -> Option<Arc<ShutdownHandles>> {
        let handles = Arc::new(ShutdownHandles {
            tap: Mutex::new(None),
            runloop: Mutex::new(None),
        });
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<bool>();
        let thread_handles = Arc::clone(&handles);

        std::thread::Builder::new()
            .name("openless-enter-watch".into())
            .spawn(move || run_loop(flag, thread_handles, ready_tx))
            .ok()?;

        // 等待 tap 安装结果，避免调用方以为装上了其实没有。
        match ready_rx.recv_timeout(std::time::Duration::from_millis(500)) {
            Ok(true) => Some(handles),
            _ => {
                log::warn!("[edit-track] enter watcher failed to install");
                None
            }
        }
    }

    pub fn stop(handles: &Arc<ShutdownHandles>) {
        if let Some(tap) = handles.tap.lock().ok().and_then(|mut g| g.take()) {
            unsafe { CGEventTapEnable(tap, false) };
        }
        if let Some(rl) = handles.runloop.lock().ok().and_then(|mut g| g.take()) {
            unsafe { CFRunLoopStop(rl) };
        }
    }

    fn run_loop(
        flag: Arc<AtomicBool>,
        handles: Arc<ShutdownHandles>,
        ready_tx: std::sync::mpsc::Sender<bool>,
    ) {
        let mask: CgEventMask = 1u64 << KEY_DOWN;
        let context = Box::into_raw(Box::new(CallbackContext {
            flag,
            handles: Arc::clone(&handles),
        }));

        unsafe {
            let tap = CGEventTapCreate(
                SESSION_EVENT_TAP,
                HEAD_INSERT,
                TAP_OPTION_LISTEN_ONLY,
                mask,
                tap_callback,
                context as *mut c_void,
            );
            if tap.is_null() {
                let _ = Box::from_raw(context);
                let _ = ready_tx.send(false);
                return;
            }
            if let Ok(mut g) = handles.tap.lock() {
                *g = Some(tap);
            }

            let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap, 0);
            let runloop = CFRunLoopGetCurrent();
            if let Ok(mut g) = handles.runloop.lock() {
                *g = Some(runloop);
            }
            CFRunLoopAddSource(runloop, source, kCFRunLoopCommonModes);
            CGEventTapEnable(tap, true);

            let _ = ready_tx.send(true);
            // 阻塞到 stop() 调用 CFRunLoopStop 为止。
            CFRunLoopRun();
            let _ = Box::from_raw(context);
        }
    }

    extern "C" fn tap_callback(
        _proxy: *mut c_void,
        event_type: CgEventType,
        event: CgEventRef,
        user_info: *mut c_void,
    ) -> CgEventRef {
        if user_info.is_null() {
            return event;
        }
        let ctx = unsafe { &*(user_info as *const CallbackContext) };

        // 系统在 tap 超时或被用户输入打断时会禁用它，必须重新使能，否则后续
        // 事件全部收不到。与 hotkey.rs 的处理一致。
        if event_type == TAP_DISABLED_BY_TIMEOUT || event_type == TAP_DISABLED_BY_USER_INPUT {
            if let Ok(g) = ctx.handles.tap.lock() {
                if let Some(tap) = *g {
                    unsafe { CGEventTapEnable(tap, true) };
                }
            }
            return event;
        }

        if event_type == KEY_DOWN {
            let keycode = unsafe { CGEventGetIntegerValueField(event, KEYBOARD_EVENT_KEYCODE) };
            if keycode == KEY_RETURN || keycode == KEY_KEYPAD_ENTER {
                // 回调里只置一个原子标志。绝不在这里读 AX 或做任何可能阻塞的事
                // ——tap 回调阻塞会被系统直接禁用。
                ctx.flag.store(true, Ordering::SeqCst);
            }
        }

        event
    }
}
