#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_variables))]
//! 编辑追踪：从「用户手动改正了刚听写出来的词」里自动学习热词。
//!
//! 流程：注入文本后抓一张基线快照 → 轮询焦点输入框直到用户提交（Enter / 切走
//! 焦点 / 静默超时）→ 粗筛掉不像纠错的编辑 → 交 LLM 判定 → 写进词条。
//!
//! 三条贯穿全流程的设计原则：
//!
//! 1. **绝不干扰主流程。** 全程在独立 task 里跑，任何一步失败都只是静默放弃这次
//!    学习机会，不影响听写、不弹错误。
//! 2. **宁可漏学，不可误学。** 误学一个词会污染之后所有听写；漏学只是少一次便利。
//!    所以每道闸门都往严格里设。
//! 3. **不碰敏感输入。** 密码框在 `focus_text` 层就被拒绝，密码管理器等 app 直接
//!    进排除名单。
//!
//! 仅 macOS 有实现；其他平台 `start` 是空操作。

pub mod diff_gate;
mod enter_watch;
mod judge;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tauri::{AppHandle, Emitter};

use crate::focus_text::{self, FocusSnapshot};
use crate::persistence::DictionaryStore;
use enter_watch::EnterWatcher;

/// 轮询焦点输入框的间隔。1 秒是延迟与开销的平衡点：AX 读取本身很轻，但更密的
/// 轮询在低电量模式下会被注意到，而用户改词通常要几秒。
const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// 静默多久后结束追踪。**每次检测到文本变化都会重置**，所以慢慢改也不会被切断。
const MAX_TRACK_TIME: Duration = Duration::from_secs(15);

/// Enter 触发时判断「当前快照是否仍是那个输入框」的相似度阈值。低于它说明输入框
/// 已被清空（聊天软件）或被命令输出覆盖（终端），应回退到上一次轮询的快照。
const SAME_FIELD_SIMILARITY: f64 = 0.6;

/// 默认排除的 app 前缀：密码管理器和钥匙串。这些地方的输入框内容绝不该被读取、
/// 更不该送去 LLM。与 `focus_text` 的密码框拦截是两道独立防线。
const EXCLUDED_BUNDLE_PREFIXES: &[&str] = &[
    "com.1password",
    "com.agilebits",
    "com.apple.keychainaccess",
    "com.bitwarden",
    "com.lastpass",
    "com.dashlane",
    "in.sinew.Enpass",
    "com.keepassium",
    "org.keepassxc",
];

/// 会话代际。每次 `start` 自增，旧 task 发现代际变了就自行退出——保证同一时刻
/// 只有一个追踪在跑，不需要显式 cancel 通道。
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// 追踪所需的外部依赖。由 coordinator 组装后传入，避免这个模块反向依赖其内部结构。
pub struct TrackingDeps {
    pub vocab: Arc<DictionaryStore>,
    pub app: Option<AppHandle>,
}

/// 启动一次编辑追踪。立即返回，实际工作在后台 task 里进行。
///
/// `injected_text` 是刚刚插入到光标处的文本（听写的最终输出）。
pub fn start(injected_text: String, deps: TrackingDeps) {
    if !cfg!(target_os = "macos") {
        return;
    }
    if injected_text.trim().is_empty() {
        return;
    }
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    tokio::spawn(async move {
        run_session(generation, injected_text, deps).await;
    });
}

/// 结束追踪的原因。仅用于日志——三种触发在后续处理上没有分支。
#[derive(Debug, Clone, Copy)]
enum Trigger {
    PressEnter,
    SwitchInputBox,
    Timeout,
}

impl Trigger {
    fn as_str(self) -> &'static str {
        match self {
            Self::PressEnter => "press_enter",
            Self::SwitchInputBox => "switch_input_box",
            Self::Timeout => "timeout",
        }
    }
}

async fn run_session(generation: u64, injected: String, deps: TrackingDeps) {
    let Some(baseline) = await_baseline(&injected).await else {
        return;
    };

    // Enter 监听装不上也继续——只是少一个触发信号，超时和焦点切换仍然有效。
    let enter_flag = Arc::new(AtomicBool::new(false));
    let _enter_watcher = EnterWatcher::start(Arc::clone(&enter_flag));

    log::info!(
        "[edit-track] started app={:?} baseline_chars={}",
        baseline.app_bundle_id.as_deref().unwrap_or("?"),
        baseline.text.chars().count()
    );

    let Some((trigger, final_text)) =
        watch_until_commit(generation, &baseline, &enter_flag).await
    else {
        // 代际变了：新的听写已经开始，本次静默让位。
        return;
    };

    log::info!("[edit-track] committed trigger={}", trigger.as_str());

    // 先把两边收缩到注入文本所在的那一段，再做闸门与判定。终端的快照是整个滚动
    // 缓冲区，不对齐的话 diff 统计和喂给 LLM 的上下文都会被历史输出淹没。
    let (aligned_baseline, aligned_final) =
        diff_gate::align_to_injection(&baseline.text, &final_text, &injected);

    // debug 级：这两段是用户输入框的原文。其余 [edit-track] 日志一律只打统计数字，
    // 内容不落盘——排查对齐是否跑偏时再单独打开。
    log::debug!(
        "[edit-track] aligned base={:?} final={:?}",
        head_for_log(&aligned_baseline),
        head_for_log(&aligned_final)
    );

    let Some(edited) = passes_gates(&aligned_baseline, &aligned_final, &injected) else {
        return;
    };

    learn_from_edit(&aligned_baseline, &edited, &deps).await;
}

/// 日志用的短摘要。对齐正确时这两段应该只有用户那一句，长度在几十字符量级；
/// 一旦看到几百字符的终端历史，就说明锚点没定位准。
fn head_for_log(text: &str) -> String {
    const MAX: usize = 120;
    let total = text.chars().count();
    if total <= MAX {
        return text.to_string();
    }
    let head: String = text.chars().take(MAX).collect();
    format!("{head}…(共{total}字符)")
}

/// 一次基线尝试的结果。区分「再等等就好」和「这里没法追踪」——前者必须重试，
/// 后者重试多少次都一样。
enum Baseline {
    Ready(Box<FocusSnapshot>),
    /// 文本还没在 AX 里出齐，值得再等。
    NotYet(usize),
    Unusable,
}

/// 等到插入的文本在 AX 里完整可见为止。
///
/// 流式插入是用模拟键盘逐字打进目标 app 的，`typer drained` 只代表事件**发**完了，
/// 目标 app 还在异步消化自己的事件队列。此刻立刻读 AX 往往只能读到前几个字符
/// （实测 33 字的插入读到过 4 字），一次性判定会把绝大多数会话误杀在门口。
///
/// 重试窗口刻意压在 3 秒内：再长就有可能把用户**已经改过**的文本当成基线，
/// 那样 diff 出来是空的，比读不到还糟。
async fn await_baseline(injected: &str) -> Option<FocusSnapshot> {
    const RETRY_INTERVAL: Duration = Duration::from_millis(200);
    const MAX_ATTEMPTS: usize = 15;

    let mut last_chars = 0;
    for attempt in 1..=MAX_ATTEMPTS {
        match capture_baseline(injected) {
            Baseline::Ready(snapshot) => return Some(*snapshot),
            Baseline::Unusable => return None,
            Baseline::NotYet(chars) => last_chars = chars,
        }
        if attempt < MAX_ATTEMPTS {
            tokio::time::sleep(RETRY_INTERVAL).await;
        }
    }
    log::info!(
        "[edit-track] skip: injected text never became visible (waited {:?}, last field_chars={})",
        RETRY_INTERVAL * MAX_ATTEMPTS as u32,
        last_chars
    );
    None
}

/// 抓基线快照并做前置检查。
fn capture_baseline(injected: &str) -> Baseline {
    let Some(snapshot) = focus_text::capture_focus_snapshot() else {
        // 读不到焦点可能只是窗口还没稳定下来，给它重试的机会。
        return Baseline::NotYet(0);
    };

    if !snapshot.editable {
        log::info!(
            "[edit-track] skip: not editable (app={:?} role={:?})",
            snapshot.app_bundle_id.as_deref().unwrap_or("?"),
            snapshot.role.as_deref().unwrap_or("?")
        );
        return Baseline::Unusable;
    }
    if is_excluded_app(&snapshot) {
        log::info!(
            "[edit-track] skip: excluded app {:?}",
            snapshot.app_bundle_id.as_deref().unwrap_or("?")
        );
        return Baseline::Unusable;
    }
    // 读不到我们刚插入的文本：可能是还没打完（重试能救），也可能是注入压根没落到
    // 这个框里（焦点被抢、粘贴失败）。两者在这一刻无法区分，一律按可重试处理，
    // 由 `await_baseline` 的窗口上限兜底。
    if !snapshot.text.contains(injected) {
        return Baseline::NotYet(snapshot.text.chars().count());
    }
    Baseline::Ready(Box::new(snapshot))
}

fn is_excluded_app(snapshot: &FocusSnapshot) -> bool {
    let Some(bundle) = snapshot.app_bundle_id.as_deref() else {
        return false;
    };
    let lower = bundle.to_lowercase();
    EXCLUDED_BUNDLE_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

/// 轮询直到用户提交。返回 `None` 表示本次会话被新会话取代，应静默退出。
async fn watch_until_commit(
    generation: u64,
    baseline: &FocusSnapshot,
    enter_flag: &Arc<AtomicBool>,
) -> Option<(Trigger, String)> {
    let mut last_text = baseline.text.clone();
    let mut last_change = Instant::now();

    loop {
        tokio::time::sleep(POLL_INTERVAL).await;

        if GENERATION.load(Ordering::SeqCst) != generation {
            log::info!("[edit-track] superseded by a newer session");
            return None;
        }

        let enter_pressed = enter_flag.load(Ordering::SeqCst);
        let current = focus_text::capture_focus_snapshot();

        let Some(current) = current else {
            // 读不到焦点（切到不支持 AX 的窗口、桌面等）——按切走处理。
            return Some((Trigger::SwitchInputBox, last_text));
        };

        if !current.same_target(baseline) {
            return Some((Trigger::SwitchInputBox, last_text));
        }

        if enter_pressed {
            let final_text = pick_text_after_enter(&current.text, &last_text);
            return Some((Trigger::PressEnter, final_text));
        }

        if current.text != last_text {
            last_text = current.text;
            last_change = Instant::now();
            continue;
        }

        if last_change.elapsed() >= MAX_TRACK_TIME {
            return Some((Trigger::Timeout, last_text));
        }
    }
}

/// Enter 按下后该用哪份文本。
///
/// 当前快照比上一次轮询新最多 1 秒，优先用它；但回车常常把输入框清空（聊天软件）
/// 或让终端把命令行换成输出——那种情况下当前快照已经不是用户改过的内容了，必须
/// 回退到回车前最后一次已知状态。用相似度区分这两种情况。
fn pick_text_after_enter(current: &str, last: &str) -> String {
    if current.trim().is_empty() {
        return last.to_string();
    }
    if diff_gate::similarity_ratio(last, current) >= SAME_FIELD_SIMILARITY {
        current.to_string()
    } else {
        last.to_string()
    }
}

/// 三道丢弃闸门。通过则返回最终文本。
fn passes_gates(baseline_text: &str, final_text: &str, injected: &str) -> Option<String> {
    if final_text.trim().is_empty() {
        log::info!("[edit-track] discard: content cleared");
        return None;
    }
    // 我们插入的文本原样还在 ⇒ 用户根本没改它。
    if final_text.contains(injected) {
        log::info!("[edit-track] discard: transcript untouched");
        return None;
    }
    let stats = diff_gate::analyze_modification(baseline_text, final_text);
    if stats.is_large {
        // 带上两侧长度：闸门的阈值全是「相对原文长度」的比例，光看 added/removed
        // 判断不了是真的大改写，还是对齐没对准让一侧凭空多出一截。内容不落盘。
        log::info!(
            "[edit-track] discard: {} (added={} removed={} base_chars={} final_chars={})",
            stats.reason.unwrap_or("large_modify"),
            stats.added,
            stats.removed,
            baseline_text.chars().count(),
            final_text.chars().count()
        );
        return None;
    }
    log::info!(
        "[edit-track] small edit detected (added={} removed={}), asking llm",
        stats.added,
        stats.removed
    );
    Some(final_text.to_string())
}

/// 交给 LLM 判定并落库。全程失败即放弃，不向用户报错。
async fn learn_from_edit(baseline_text: &str, edited: &str, deps: &TrackingDeps) {
    // 恒开 thinking，**不跟随** `prefs.llm_thinking_enabled`：用户关掉它是嫌听写等得久，
    // 而判定发生在提交之后、纯后台，没有人在等这几百毫秒。这里省推理只会换来更差的
    // 判定——实测轻量模型在关闭推理时对这个任务判不稳，同一段输入反复给 null，
    // 功能等于失效。每次听写至多一次调用且有节流，成本可控。
    //
    // 传 `true` 不等于强行塞推理参数：`apply_openai_compatible_thinking_control`
    // 按渠道声明分派，未声明的渠道走 `None` 分支不下发任何字段，OpenAI 还额外按
    // 模型名过滤（非推理模型下发 reasoning_effort 会 400）。所以模型不支持时，
    // 这里自动退化成一次普通调用，不需要在本模块再做一遍能力检测。
    let provider = match crate::coordinator::build_active_llm_provider(true) {
        Ok(p) => p,
        Err(e) => {
            log::info!("[edit-track] no usable llm provider: {e}");
            return;
        }
    };

    let Some(term) = judge::judge_correction(&provider, baseline_text, edited).await else {
        log::info!("[edit-track] llm found no term to learn");
        return;
    };

    match deps.vocab.learn(term.clone()) {
        Ok(Some(entry)) => {
            log::info!("[edit-track] learned new vocab term: {term}");
            notify_learned(deps, &entry.phrase, &entry.id);
        }
        Ok(None) => {
            log::info!("[edit-track] term already in vocab, skipped: {term}");
        }
        Err(e) => {
            log::error!("[edit-track] failed to persist learned term: {e}");
        }
    }
}

fn notify_learned(deps: &TrackingDeps, phrase: &str, id: &str) {
    let Some(app) = deps.app.as_ref() else {
        return;
    };
    let _ = app.emit(
        "vocab:word-learned",
        serde_json::json!({ "phrase": phrase, "id": id }),
    );
    // 提示必须显示在胶囊窗口上：自动学词恰恰发生在用户正埋头在**别的 app** 里打字的
    // 时候，主窗口那会儿几乎必然是收起的——挂在主窗口的 toast 等于没有提示。
    crate::coordinator::show_capsule_for_vocab_toast(app);
    // 复用既有事件让词条列表刷新（Vocab 页面已经订阅了它）。
    let _ = app.emit("vocab:updated", 0u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(bundle: Option<&str>, text: &str, editable: bool) -> FocusSnapshot {
        FocusSnapshot {
            text: text.to_string(),
            app_bundle_id: bundle.map(str::to_string),
            app_name: None,
            editable,
            role: None,
        }
    }

    #[test]
    fn excluded_apps_are_matched_by_prefix_case_insensitively() {
        assert!(is_excluded_app(&snapshot(
            Some("com.1Password.1Password7"),
            "",
            true
        )));
        assert!(is_excluded_app(&snapshot(Some("org.keepassxc.app"), "", true)));
        assert!(!is_excluded_app(&snapshot(
            Some("com.apple.Terminal"),
            "",
            true
        )));
        assert!(!is_excluded_app(&snapshot(None, "", true)));
    }

    #[test]
    fn gate_rejects_cleared_and_untouched_content() {
        let baseline = "用 clod code 跑测试";
        assert!(passes_gates(baseline, "   ", "clod code").is_none());
        // 插入的文本原样还在 ⇒ 没改。
        assert!(passes_gates(baseline, baseline, "clod code").is_none());
    }

    #[test]
    fn gate_accepts_single_term_fix() {
        let baseline = "用 clod code 跑测试";
        let edited = "用 Claude Code 跑测试";
        assert_eq!(
            passes_gates(baseline, edited, "clod code").as_deref(),
            Some(edited)
        );
    }

    #[test]
    fn gate_rejects_full_rewrite() {
        assert!(passes_gates(
            "用 clod code 跑测试",
            "帮我把这段代码重构一下并补上完整的单元测试和文档注释",
            "clod code"
        )
        .is_none());
    }

    #[test]
    fn after_enter_prefers_current_snapshot_when_field_intact() {
        let last = "用 clod code 跑测试";
        let current = "用 Claude Code 跑测试";
        assert_eq!(pick_text_after_enter(current, last), current);
    }

    #[test]
    fn after_enter_falls_back_when_field_cleared() {
        let last = "用 Claude Code 跑测试";
        assert_eq!(pick_text_after_enter("", last), last);
        assert_eq!(pick_text_after_enter("   ", last), last);
    }

    #[test]
    fn after_enter_falls_back_when_terminal_replaced_line_with_output() {
        // 终端回车后 AX 读到的是命令输出，与回车前的内容几乎无重叠。
        let last = "python train.py --lr 3e-4";
        let current = "Epoch 1/10 loss=2.31 acc=0.42\nEpoch 2/10 loss=1.88 acc=0.55";
        assert_eq!(pick_text_after_enter(current, last), last);
    }
}
