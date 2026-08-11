#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_variables))]
//! 读取当前焦点输入框的**完整内容** + 前台 app 标识。
//!
//! 与既有 AX 代码互补：`selection.rs` 只读选区（`AXSelectedText`），`lib.rs` 的
//! `macos_ax` 只读光标 rect。这里要的是整个输入框的文本，供 `edit_tracking` 做
//! 「注入时 vs 提交时」的对比。
//!
//! 安全约束：密码框（`AXSubrole == AXSecureTextField`）**直接返回 `None`**，
//! 任何情况下都不采集——编辑追踪会把内容送给 LLM，密码绝不能走这条路。
//!
//! 非 macOS 平台恒返回 `None`（编辑追踪当前仅 macOS，见 issue 计划）。

/// 单次读取的文本上限。超出部分截断——语音输入的输入框极少超过这个量级，
/// 而读超长文本（编辑器全文）既无意义又会拖慢 1 秒一次的轮询。
/// 与 `selection.rs::SELECTION_MAX_CHARS` 取同一量级。
const FOCUS_TEXT_MAX_CHARS: usize = 4000;

/// 焦点输入框的一次快照。
#[derive(Debug, Clone)]
pub struct FocusSnapshot {
    /// `AXValue` 读到的完整文本，已按 `FOCUS_TEXT_MAX_CHARS` 截断。
    pub text: String,
    pub app_bundle_id: Option<String>,
    pub app_name: Option<String>,
    /// 焦点控件是否可编辑。false 说明焦点落在只读控件上，调用方应放弃追踪
    /// ——只读控件里不可能出现用户修正。
    pub editable: bool,
    /// `AXRole`，仅用于诊断日志。这个功能失败时几乎总是卡在「焦点元素长什么样」，
    /// 而 role 是唯一能把「终端」「网页输入框」「不支持 AX 的控件」区分开的线索。
    pub role: Option<String>,
}

impl FocusSnapshot {
    /// 两次快照是否落在同一个输入框上。用 bundle id 判断即可：真正要防的是
    /// 「用户切到别的 app 继续打字」被误当成对本次听写的修正。
    pub fn same_target(&self, other: &FocusSnapshot) -> bool {
        self.app_bundle_id == other.app_bundle_id
    }
}

/// 抓取当前焦点输入框快照。
///
/// 返回 `None` 的情况（调用方一律按「不可追踪」处理）：
/// - 缺少辅助功能权限 / 当前没有焦点元素
/// - 焦点元素不支持 `AXValue`（非文本控件）
/// - **焦点是密码框**
/// - 非 macOS 平台
#[cfg(target_os = "macos")]
pub fn capture_focus_snapshot() -> Option<FocusSnapshot> {
    let (text, editable, role) = macos_ax::read_focused_value()?;
    let (app_name, app_bundle_id) = macos_ax::front_app_identity();
    Some(FocusSnapshot {
        text: truncate_chars(&text),
        app_bundle_id,
        app_name,
        editable,
        role,
    })
}

#[cfg(not(target_os = "macos"))]
pub fn capture_focus_snapshot() -> Option<FocusSnapshot> {
    None
}

/// 按字符（而非字节）截断，避免在多字节边界上切裂。
///
/// 保留**末尾**而不是开头：终端把整个滚动缓冲区当作 `AXValue` 返回（实测轻松顶满
/// 4000 字符上限），而刚插入的听写文本和光标都在最后。截前面等于把唯一有用的那段
/// 丢掉，`contains(injected)` 永远失配，终端场景直接失效。
/// 普通输入框内容短，走不到这个分支，行为不变。
///
/// 这里**没有**照抄 Typeless——逆向 `libContextHelper.dylib` 的结论是它也没解决这个
/// 问题：`getFocusedVisibleText(maxLength, timeoutMs)` 靠 `collectVisibleTexts` 深度
/// 优先遍历子元素（maxDepth=50）累加到 `maxLength` 为止，全库只有 `prefix`、没有
/// `suffix`，且那两处 `prefix` 只用于把最后一个元素裁到刚好填满配额。对终端这种
/// 「焦点就是单个 `AXTextArea`、`AXValue` 即整个 scrollback」的控件，它的遍历退化成
/// 和直接读 `AXValue` 一样，一样会截掉尾部。另外它全程不读 `AXSelectedTextRange`
/// （该字符串在 dylib 里根本不存在），所以也不存在「以光标为中心开窗」那套做法。
fn truncate_chars(text: &str) -> String {
    let total = text.chars().count();
    if total <= FOCUS_TEXT_MAX_CHARS {
        return text.to_string();
    }
    text.chars().skip(total - FOCUS_TEXT_MAX_CHARS).collect()
}

// ─────────────────────────── macOS AX read ───────────────────────────

#[cfg(target_os = "macos")]
mod macos_ax {
    use std::ffi::{c_void, CStr};
    use std::os::raw::c_char;

    #[repr(C)]
    struct OpaqueAxRef(c_void);
    type AxUiElementRef = *mut OpaqueAxRef;
    type CFStringRef = *const c_void;
    type CFTypeRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CFTypeID = usize;
    type AxError = i32;

    const AX_ERROR_SUCCESS: AxError = 0;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXUIElementCreateSystemWide() -> AxUiElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AxUiElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> AxError;
        fn AXUIElementIsAttributeSettable(
            element: AxUiElementRef,
            attribute: CFStringRef,
            settable: *mut u8,
        ) -> AxError;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: CFTypeRef);
        fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
        fn CFStringGetTypeID() -> CFTypeID;
        fn CFStringCreateWithCString(
            allocator: CFAllocatorRef,
            cstr: *const c_char,
            encoding: u32,
        ) -> CFStringRef;
        fn CFStringGetCStringPtr(s: CFStringRef, encoding: u32) -> *const c_char;
        fn CFStringGetCString(
            s: CFStringRef,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFStringGetLength(s: CFStringRef) -> isize;
        fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
    }

    /// 读焦点元素的 `AXValue`、可编辑性，以及 `AXRole`（仅用于诊断日志）。
    ///
    /// 返回 `None`：无权限 / 无焦点 / 密码框 / `AXValue` 不是字符串（如 slider）。
    pub fn read_focused_value() -> Option<(String, bool, Option<String>)> {
        unsafe {
            let focused = focused_element()?;

            // 密码框在读取任何内容**之前**拦截。
            if is_secure_field(focused) {
                CFRelease(focused as CFTypeRef);
                log::debug!("[focus-text] secure text field — refusing to read");
                return None;
            }

            let Some(value_attr) = cfstring_from_static(b"AXValue\0") else {
                CFRelease(focused as CFTypeRef);
                return None;
            };

            let mut value: CFTypeRef = std::ptr::null();
            let err = AXUIElementCopyAttributeValue(focused, value_attr, &mut value);
            if err != AX_ERROR_SUCCESS || value.is_null() {
                CFRelease(value_attr);
                CFRelease(focused as CFTypeRef);
                return None;
            }

            // AXValue 对非文本控件会返回 CFNumber / AXValue 结构体等，必须先验类型，
            // 否则 cfstring_to_rust 会读到垃圾。
            if CFGetTypeID(value) != CFStringGetTypeID() {
                CFRelease(value);
                CFRelease(value_attr);
                CFRelease(focused as CFTypeRef);
                return None;
            }

            let text = cfstring_to_rust(value);
            CFRelease(value);

            // 可编辑性首选 AXValue 是否 settable——它能自然覆盖 web 输入框、Electron
            // 控件这些 role 不规范的场景。
            let mut settable: u8 = 0;
            let settable_err = AXUIElementIsAttributeSettable(focused, value_attr, &mut settable);
            let value_settable = settable_err == AX_ERROR_SUCCESS && settable != 0;

            let role = copy_string_attribute(focused, b"AXRole\0");
            let subrole = copy_string_attribute(focused, b"AXSubrole\0");

            // 但 settable 单独用会漏掉终端：终端视图的内容不是经 AX 写入的，AXValue
            // 一律不可写——而「在终端里改一个词再回车」恰恰是这个功能最主要的场景。
            //
            // 白名单取自 Typeless 的 ContextHelper（它的 dylib 引用了 AXRole/AXSubrole
            // 却**完全没有** AXUIElementIsAttributeSettable，可见它从一开始就没走
            // settable 这条路）。subrole 那两个尤其关键：终端和聊天输入框的 role 常常
            // 是泛化的，真正标明「这是多行可输入区域」的是 subrole。
            //
            // 误放行的代价有限：调用方还有「必须能读到刚插入的文本」那道闸门兜着。
            let role_is_text = matches!(
                role.as_deref(),
                Some("AXTextArea") | Some("AXTextField") | Some("AXComboBox")
            ) || matches!(
                subrole.as_deref(),
                Some("AXMultiLineTextArea") | Some("AXMultiLineTextField") | Some("AXSearchField")
            );
            let editable = value_settable || role_is_text;
            let role = match (role, subrole) {
                (Some(r), Some(s)) => Some(format!("{r}/{s}")),
                (r, None) => r,
                (None, s) => s,
            };

            CFRelease(value_attr);
            CFRelease(focused as CFTypeRef);

            text.map(|t| (t, editable, role))
        }
    }

    /// 前台 app 的 (localizedName, bundleIdentifier)。
    pub fn front_app_identity() -> (Option<String>, Option<String>) {
        use objc2::msg_send;
        use objc2::runtime::{AnyClass, AnyObject};

        unsafe {
            let Some(cls) = AnyClass::get("NSWorkspace") else {
                return (None, None);
            };
            let workspace: *mut AnyObject = msg_send![cls, sharedWorkspace];
            if workspace.is_null() {
                return (None, None);
            }
            let app: *mut AnyObject = msg_send![workspace, frontmostApplication];
            if app.is_null() {
                return (None, None);
            }
            let name_obj: *mut AnyObject = msg_send![app, localizedName];
            let bundle_obj: *mut AnyObject = msg_send![app, bundleIdentifier];
            (ns_string_to_rust(name_obj), ns_string_to_rust(bundle_obj))
        }
    }

    unsafe fn focused_element() -> Option<AxUiElementRef> {
        let system = AXUIElementCreateSystemWide();
        if system.is_null() {
            return None;
        }
        let Some(focused_attr) = cfstring_from_static(b"AXFocusedUIElement\0") else {
            CFRelease(system as CFTypeRef);
            return None;
        };
        let mut focused: CFTypeRef = std::ptr::null();
        let err = AXUIElementCopyAttributeValue(system, focused_attr, &mut focused);
        CFRelease(system as CFTypeRef);
        CFRelease(focused_attr);
        if err != AX_ERROR_SUCCESS || focused.is_null() {
            return None;
        }
        Some(focused as AxUiElementRef)
    }

    /// `AXSubrole == AXSecureTextField` 即密码框。读不到 subrole 时按「不是密码框」
    /// 处理——绝大多数普通输入框根本没有 subrole。
    unsafe fn is_secure_field(element: AxUiElementRef) -> bool {
        copy_string_attribute(element, b"AXSubrole\0").as_deref() == Some("AXSecureTextField")
    }

    /// 读一个字符串型 AX 属性。属性缺失、类型不是 CFString 时返回 `None`。
    unsafe fn copy_string_attribute(element: AxUiElementRef, attr: &[u8]) -> Option<String> {
        let attr_ref = cfstring_from_static(attr)?;
        let mut value: CFTypeRef = std::ptr::null();
        let err = AXUIElementCopyAttributeValue(element, attr_ref, &mut value);
        CFRelease(attr_ref);
        if err != AX_ERROR_SUCCESS || value.is_null() {
            return None;
        }
        if CFGetTypeID(value) != CFStringGetTypeID() {
            CFRelease(value);
            return None;
        }
        let out = cfstring_to_rust(value);
        CFRelease(value);
        out
    }

    unsafe fn cfstring_from_static(bytes_with_nul: &[u8]) -> Option<CFStringRef> {
        let cstr = CStr::from_bytes_with_nul(bytes_with_nul).ok()?;
        let s =
            CFStringCreateWithCString(std::ptr::null(), cstr.as_ptr(), K_CF_STRING_ENCODING_UTF8);
        if s.is_null() {
            None
        } else {
            Some(s)
        }
    }

    unsafe fn cfstring_to_rust(s: CFStringRef) -> Option<String> {
        let direct = CFStringGetCStringPtr(s, K_CF_STRING_ENCODING_UTF8);
        if !direct.is_null() {
            let cstr = CStr::from_ptr(direct);
            return cstr.to_str().ok().map(|s| s.to_string());
        }
        let length = CFStringGetLength(s);
        if length <= 0 {
            return Some(String::new());
        }
        let max_bytes = CFStringGetMaximumSizeForEncoding(length, K_CF_STRING_ENCODING_UTF8) + 1;
        let mut buf: Vec<u8> = vec![0; max_bytes as usize];
        let ok = CFStringGetCString(
            s,
            buf.as_mut_ptr() as *mut c_char,
            max_bytes,
            K_CF_STRING_ENCODING_UTF8,
        );
        if !ok {
            return None;
        }
        let cstr = CStr::from_ptr(buf.as_ptr() as *const c_char);
        cstr.to_str().ok().map(|s| s.to_string())
    }

    unsafe fn ns_string_to_rust(ns_string: *mut objc2::runtime::AnyObject) -> Option<String> {
        use objc2::msg_send;
        if ns_string.is_null() {
            return None;
        }
        let utf8: *const c_char = msg_send![ns_string, UTF8String];
        if utf8.is_null() {
            return None;
        }
        let s = CStr::from_ptr(utf8).to_string_lossy().into_owned();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_chars_keeps_multibyte_boundaries() {
        let long: String = "中".repeat(FOCUS_TEXT_MAX_CHARS + 100);
        let out = truncate_chars(&long);
        assert_eq!(out.chars().count(), FOCUS_TEXT_MAX_CHARS);
        // 没有在字节边界上切裂 —— 能正常还原成合法 UTF-8。
        assert!(out.chars().all(|c| c == '中'));
    }

    #[test]
    fn truncate_chars_passes_short_text_through() {
        assert_eq!(truncate_chars("hello 世界"), "hello 世界");
    }

    #[test]
    fn same_target_compares_bundle_id() {
        let mk = |bundle: Option<&str>| FocusSnapshot {
            text: String::new(),
            app_bundle_id: bundle.map(str::to_string),
            app_name: None,
            editable: true,
            role: None,
        };
        assert!(mk(Some("com.apple.Terminal")).same_target(&mk(Some("com.apple.Terminal"))));
        assert!(!mk(Some("com.apple.Terminal")).same_target(&mk(Some("com.tinyspeck.slackmacgap"))));
    }
}
