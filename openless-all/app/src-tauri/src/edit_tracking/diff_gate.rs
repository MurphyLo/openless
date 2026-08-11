//! 编辑规模粗筛：区分「用户改了个把词」和「用户把整段重写了」。
//!
//! 这一层**不判断改了哪个词**，只回答「这次编辑值不值得送 LLM 判定」。设计取向
//! 是宁可放过也不误杀——真正的判定成本在 LLM 那边，这里只挡掉明显无效的情况：
//! 整段重写、大面积删除、只动了标点。
//!
//! 阈值沿用 Typeless 的经验值（逆向自其 `analysisModification`），但有两处修正：
//! 1. 全部按 `chars()` 而非字节计数。原实现是 JS，天然按 UTF-16 code unit，直接
//!    照抄 `len()` 会让中文场景的阈值失真到不可用。
//! 2. 增加「只改了标点/空白」的快速排除——原实现没有，这类编辑送到 LLM 必然
//!    返回 null，白烧一次调用。
//!
//! 零新增依赖：只需要 added/removed 的**数量**，LCS 长度就够，不必引入 diff crate。

/// 参与比较的最大字符数。语音输入的输入框极少超过这个量级；截断后 LCS 的
/// O(n·m) 最坏 10⁶ 次整数运算，对 1 秒一次的轮询完全无压力。
const COMPARE_MAX_CHARS: usize = 1000;

/// 一次编辑的规模统计。字段全部以「归一化 + 截断后的字符」为单位。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModificationStats {
    pub added: usize,
    pub removed: usize,
    pub changed: usize,
    /// true 表示「改动太大，不像是在纠正某个词」，调用方应丢弃本次追踪。
    pub is_large: bool,
    /// 命中的丢弃原因，仅用于日志。`is_large == false` 时为 `None`。
    pub reason: Option<&'static str>,
}

/// 比较注入时的文本与提交时的文本，判断这次编辑是否值得进一步判定。
pub fn analyze_modification(original: &str, current: &str) -> ModificationStats {
    let a = tail_chars(&normalize(original));
    let b = tail_chars(&normalize(current));

    let lcs = lcs_len(&a, &b);
    let removed = a.len().saturating_sub(lcs);
    let added = b.len().saturating_sub(lcs);
    let changed = added + removed;
    let orig_len = a.len();

    let mk = |is_large: bool, reason: Option<&'static str>| ModificationStats {
        added,
        removed,
        changed,
        is_large,
        reason,
    };

    // 内容被砍掉 80% 以上：用户清空重来，不是在纠错。
    // 这条比的是进函数时的完整长度（未经本函数的 1000 字符窗口裁剪），才能捕捉长文本
    // 被整体删空的情况。注意调用方传进来的快照本身已被 `FOCUS_TEXT_MAX_CHARS` 截过，
    // 所以在终端那种超长缓冲区下两侧都顶在上限，这条自然不触发——正确，终端内容的
    // 长度波动（滚动、清屏）本来就不该被当成「用户清空了输入」。
    if current.chars().count() * 5 < original.chars().count() {
        return mk(true, Some("shrunk_beyond_80_percent"));
    }
    // 删除量超过原文一半：大面积改写。
    if removed * 2 > orig_len {
        return mk(true, Some("removed_over_half"));
    }
    // 总变更量超过原文 2 倍：几乎等于换了段内容。
    if changed > orig_len * 2 {
        return mk(true, Some("changed_over_2x"));
    }
    // 只动了标点/空白：形态上是「小改动」，但绝不可能是词汇纠错。
    // 提前挡掉，省一次 LLM 调用。
    if is_punctuation_or_space_only_change(&a, &b) {
        return mk(true, Some("punctuation_or_space_only"));
    }

    mk(false, None)
}

/// 两段文本的相似度：LCS 长度 ÷ 较长一方的长度，取值 `[0.0, 1.0]`。
///
/// 供追踪状态机判断「回车后读到的还是刚才那个输入框的内容吗」——聊天软件会清空
/// 输入框，终端会把命令行换成输出，两种情况相似度都会掉到很低。
pub fn similarity_ratio(a: &str, b: &str) -> f64 {
    let av = tail_chars(&normalize(a));
    let bv = tail_chars(&normalize(b));
    let longer = av.len().max(bv.len());
    if longer == 0 {
        return 1.0;
    }
    lcs_len(&av, &bv) as f64 / longer as f64
}

/// 候选行块最多跨几行。终端会按宽度折行，一句话可能占好几行。
const MAX_SPAN_LINES: usize = 4;

/// 认定「这就是用户改后的那句」所需的最低覆盖率：注入原文有多大比例还留在候选里。
///
/// 用**覆盖率**而不是双向相似度，是因为终端行普遍带 shell prompt 前缀。双向相似度
/// 拿 `LCS / max(两边长度)` 算，二十来个字符的 prompt 就能把一句只改了一个字的话
/// 稀释到 0.5 上下，正好卡在门槛上抖动。覆盖率只看「原句还剩多少」，与前缀长度无关。
const MIN_SEGMENT_COVERAGE: f64 = 0.6;

/// 把基线与提交时文本双双收缩到「用户真正编辑的那一句」。
///
/// 存在的理由是终端：它的 `AXValue` 是整个滚动缓冲区，两次采样之间缓冲区在增长，
/// 于是同样取末 N 字符的两个窗口**整体平移**了。平移出去的头部全被算成 removed、
/// 新进来的尾部全被算成 added——实测一次只改了几个字符的编辑被统计成
/// `added=327 removed=327`，而送进 LLM 的窗口里塞满了终端历史输出，判定必然失败。
///
/// 基线侧直接取注入原文：它是确定的，不像 `AXValue` 那样会拖上 shell prompt 和
/// 分隔线。提交侧则按行滑窗，找与注入原文最相似的那个行块。
///
/// **不用锚点定位**——第一版拿注入文本前 32 字符当锚点 `rfind` 回来，在 Ghostty 里
/// 那段正好是 `───` 分隔线，而分隔线满缓冲区都是；更要命的是注入文本**之后**还有
/// 一条，`rfind` 命中的是它，于是整句话被跳过，截出来只剩装饰线。相似度滑窗不依赖
/// 任何片段的唯一性，重复的 prompt 和分隔线不会干扰它。
///
/// Typeless 的 `analysisModification(original, current, refinedText)` 也把注入文本
/// 传到了这一层，但函数体里一次都没用——它在终端下同样会踩窗口平移。这里补上的
/// 就是它预留却没实现的那一步。
///
/// 找不到足够相似的行块（用户清空重来、终端刷屏）就原样返回，交给后续闸门处置。
pub fn align_to_injection(original: &str, current: &str, injected: &str) -> (String, String) {
    let Some(edited) = locate_edited_segment(current, injected) else {
        return (original.to_string(), current.to_string());
    };
    // 基线侧走同一套定位，而不是直接用注入原文。终端行带着 shell prompt，只有两边
    // 都保留它，prompt 才会成为公共前缀被 LCS 抵消掉；否则整段 prompt 全被算成
    // added——实测 zsh 的长 prompt 就是这样把一次改一个词的编辑顶成
    // `changed_over_2x` 而被闸门丢掉的。
    //
    // 基线里注入文本是原样存在的，覆盖率必然是 1.0，定位不会失手；真失手了就退回
    // 注入原文，那是最坏情况下仍然正确的一侧。
    let base = locate_edited_segment(original, injected).unwrap_or_else(|| injected.to_string());
    (base, edited)
}

/// 在提交后的文本里找回「注入的那句话」现在的样子。
///
/// 先按覆盖率筛掉不相干的行，再在合格候选里挑**长度最接近注入原文**的那个。后半步
/// 是关键：包含整句的那一行和「它 + 后面几行装饰」都能满足覆盖率，取最紧凑的才能
/// 把 prompt、分隔线这些附带内容挡在外面。
fn locate_edited_segment(current: &str, injected: &str) -> Option<String> {
    let target: Vec<char> = normalize(injected).chars().collect();
    let target_len = target.len();
    if target_len == 0 {
        return None;
    }
    // 长度上限只为省 LCS，放得宽松：终端行普遍带 prompt 前缀，卡太紧会把正确候选筛掉。
    let (min_len, max_len) = (target_len / 2, target_len * 4 + 80);

    let lines: Vec<&str> = current.lines().collect();
    // (多余字符数, 覆盖率, 候选原文)
    let mut best: Option<(usize, f64, String)> = None;

    for start in 0..lines.len() {
        for span in 1..=MAX_SPAN_LINES.min(lines.len() - start) {
            let candidate = lines[start..start + span].join("\n");
            let cand: Vec<char> = normalize(&candidate).chars().collect();
            if cand.len() < min_len || cand.len() > max_len {
                continue;
            }
            let coverage = lcs_len(&target, &cand) as f64 / target_len as f64;
            if coverage < MIN_SEGMENT_COVERAGE {
                continue;
            }
            let excess = cand.len().abs_diff(target_len);
            let better = match &best {
                None => true,
                Some((best_excess, best_coverage, _)) => {
                    excess < *best_excess || (excess == *best_excess && coverage > *best_coverage)
                }
            };
            if better {
                best = Some((excess, coverage, candidate));
            }
        }
    }

    best.map(|(_, _, segment)| segment)
}

/// 取末尾若干字符参与比较。
///
/// 与 `focus_text::truncate_chars` 同理：终端的 `AXValue` 是整个滚动缓冲区，用户
/// 改的词在最后。取开头只会拿到两侧完全相同的历史输出，diff 恒为 0，编辑再明显
/// 也被判成「没改」。
fn tail_chars(text: &str) -> Vec<char> {
    let chars: Vec<char> = text.chars().collect();
    let start = chars.len().saturating_sub(COMPARE_MAX_CHARS);
    chars[start..].to_vec()
}

/// 归一化：去掉换行与零宽字符。
///
/// 换行在不同输入框里行为不一致（有的 Enter 提交、有的插入 `\n`），零宽字符则
/// 是富文本控件常见的隐形噪声——两者都会让 diff 统计虚高。
fn normalize(text: &str) -> String {
    text.chars()
        .filter(|c| !matches!(c, '\r' | '\n'))
        .filter(|c| {
            !matches!(
                c,
                '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{200E}' | '\u{200F}' | '\u{FEFF}'
            )
        })
        .collect()
}

/// 剥掉标点和空白后两串是否相同。相同 ⇒ 这次编辑只动了标点/空白。
fn is_punctuation_or_space_only_change(a: &[char], b: &[char]) -> bool {
    let strip = |chars: &[char]| -> Vec<char> {
        chars
            .iter()
            .copied()
            .filter(|c| !c.is_whitespace() && !is_punctuation(*c))
            .collect()
    };
    strip(a) == strip(b)
}

/// 覆盖 ASCII 标点与 CJK 常用全角标点。`char::is_ascii_punctuation` 不认全角，
/// 而中文听写的标点差异几乎全是全角。
fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            c,
            '，' | '。'
                | '、'
                | '；'
                | '：'
                | '？'
                | '！'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '（'
                | '）'
                | '《'
                | '》'
                | '—'
                | '…'
                | '·'
        )
}

/// 最长公共子序列长度。滚动数组，空间 O(min 维度)。
fn lcs_len(a: &[char], b: &[char]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let mut prev = vec![0usize; b.len() + 1];
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = 0;
        for j in 1..=b.len() {
            cur[j] = if a[i - 1] == b[j - 1] {
                prev[j - 1] + 1
            } else {
                cur[j - 1].max(prev[j])
            };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_large(original: &str, current: &str) -> bool {
        analyze_modification(original, current).is_large
    }

    fn reason(original: &str, current: &str) -> Option<&'static str> {
        analyze_modification(original, current).reason
    }

    #[test]
    fn single_word_fix_passes_english() {
        assert!(!is_large(
            "let's ask clod code about this bug",
            "let's ask Claude Code about this bug"
        ));
    }

    #[test]
    fn single_word_fix_passes_chinese() {
        assert!(!is_large(
            "用克劳德 code 跑一下这个测试",
            "用 Claude Code 跑一下这个测试"
        ));
    }

    #[test]
    fn short_chinese_term_fix_passes() {
        // 「跟目录」→「根目录」：一个字的改动，中文短句最典型的 ASR 错误。
        assert!(!is_large("切换到跟目录再执行", "切换到根目录再执行"));
    }

    #[test]
    fn full_rewrite_is_rejected() {
        assert!(is_large(
            "今天天气不错适合出去走走",
            "麻烦帮我把这个函数重构一下，顺便补上单元测试"
        ));
    }

    #[test]
    fn clearing_content_is_rejected() {
        assert_eq!(
            reason("这是一段完整的语音输入内容", ""),
            Some("shrunk_beyond_80_percent")
        );
    }

    #[test]
    fn large_deletion_is_rejected() {
        // 保留开头一小截，其余删光 —— 命中「删除超一半」。
        let original = "第一句话第二句话第三句话第四句话第五句话";
        let current = "第一句话第二句";
        assert!(is_large(original, current));
    }

    #[test]
    fn punctuation_only_change_is_rejected() {
        assert_eq!(
            reason("你好世界，这是测试。", "你好世界 这是测试"),
            Some("punctuation_or_space_only")
        );
        assert_eq!(
            reason("hello, world.", "hello world"),
            Some("punctuation_or_space_only")
        );
    }

    #[test]
    fn newline_and_zero_width_are_normalized_away() {
        // 只多了换行与零宽字符 ⇒ 归一化后两串相同，变更量为 0。
        let noise_only = analyze_modification("abc def", "abc\u{200B}\n def");
        assert_eq!(noise_only.changed, 0);
        // 变更量为 0 意味着用户根本没改内容，理应丢弃 —— 命中「只动了标点/空白」那道闸门。
        assert_eq!(noise_only.reason, Some("punctuation_or_space_only"));

        // 真实改动混入同样的噪声：噪声不该让统计虚高，「跟」→「根」仍是 1 增 1 删。
        let with_real_edit = analyze_modification("切换到跟目录", "切换到根\u{200B}\n目录");
        assert_eq!(with_real_edit.added, 1);
        assert_eq!(with_real_edit.removed, 1);
        assert!(!with_real_edit.is_large);
    }

    #[test]
    fn stats_count_by_chars_not_bytes() {
        // 「跟」→「根」：1 增 1 删。若按字节算会是 3 增 3 删，阈值判断随之失真。
        let stats = analyze_modification("跟目录", "根目录");
        assert_eq!(stats.added, 1);
        assert_eq!(stats.removed, 1);
    }

    #[test]
    fn appending_a_word_is_not_large() {
        // 用户补了个词而非重写 —— 应放行，交给 LLM 判定（多半返回 null）。
        assert!(!is_large("跑一下测试", "跑一下单元测试"));
    }

    #[test]
    fn similarity_ratio_spans_full_range() {
        assert!((similarity_ratio("abc", "abc") - 1.0).abs() < f64::EPSILON);
        assert!((similarity_ratio("", "") - 1.0).abs() < f64::EPSILON);
        assert_eq!(similarity_ratio("abc", ""), 0.0);
        // 一个词的改动 —— 相似度应该很高。
        assert!(similarity_ratio("用 clod code 跑测试", "用 Claude Code 跑测试") > 0.6);
        // 终端回车后换成了输出 —— 相似度应该很低。
        assert!(
            similarity_ratio(
                "python train.py --lr 3e-4",
                "Epoch 1/10 loss=2.31 acc=0.42\nEpoch 2/10 loss=1.88 acc=0.55"
            ) < 0.6
        );
    }

    #[test]
    fn edit_at_tail_of_long_buffer_is_detected() {
        // 终端场景：AXValue 是整个滚动缓冲区，用户改的词在最末尾。
        // 取开头比较的话两侧的 1000 字符完全相同，changed 恒为 0，编辑会被
        // 「只动了标点/空白」那道闸门吞掉；取末尾才看得见真正的改动。
        let scrollback: String = "历史输出行\n".repeat(400);
        let original = format!("{scrollback}我觉得 Maffta 最可爱");
        let current = format!("{scrollback}我觉得 Mafuta 最可爱");

        let stats = analyze_modification(&original, &current);
        assert!(stats.changed > 0, "尾部改动必须可见");
        assert!(!stats.is_large);
        assert_eq!(stats.reason, None);

        // 相似度同理：绝大部分内容没变，不该被误判成「换了个输入框」。
        assert!(similarity_ratio(&original, &current) > 0.9);
    }

    #[test]
    fn injection_anchor_strips_scrollback_and_window_drift() {
        // 终端实况：baseline 与 current 都是「末 N 字符」窗口，且因为缓冲区在增长，
        // 两个窗口整体平移了——baseline 看得到的开头几行，current 里已经滚出去了。
        let injected = "我觉得 labuladong 最可爱的一点是它从来不生气";
        let baseline = format!("{}$ {injected}", "早期输出行\n".repeat(30));
        let current = format!(
            "{}$ 我觉得 labuladang 最可爱的一点是它从来不生气",
            "早期输出行\n".repeat(28)
        );

        // 不对齐：窗口平移把两侧的历史输出错开，变更量虚高到淹没真实编辑。
        let raw = analyze_modification(&baseline, &current);

        let (a, b) = align_to_injection(&baseline, &current, injected);
        // 对齐后只剩用户真正编辑的那一句，历史输出全部剥掉。两侧都保留 "$ " 提示符，
        // 它是公共前缀，不会算进变更量。
        assert_eq!(a, format!("$ {injected}"));
        assert_eq!(b, "$ 我觉得 labuladang 最可爱的一点是它从来不生气");

        let aligned = analyze_modification(&a, &b);
        assert!(!aligned.is_large);
        assert!(
            aligned.changed < raw.changed,
            "对齐必须显著压低虚假变更量：raw={} aligned={}",
            raw.changed,
            aligned.changed
        );
        // 「o→a」一个字符的改动：1 增 1 删，提示符两侧对称抵消。
        assert_eq!(aligned.added, 1);
        assert_eq!(aligned.removed, 1);
    }

    #[test]
    fn injection_alignment_ignores_repeated_decorations() {
        // Ghostty 实况：注入文本前后都是 ─── 分隔线。第一版拿「注入文本之前 32 字符」
        // 当锚点 `rfind`，命中的是**后面**那条分隔线，把整句话整个跳过，截出来只剩装饰。
        let injected = "请你看一看 Peter Berg 有没有成功把这个问题解决。";
        let rule = "─".repeat(80);
        let baseline = format!("{rule}\n{injected}\n{rule}");
        let current = format!("{rule}\n请你看一看 Peterburg 有没有成功把这个问题解决。\n{rule}");

        let (a, b) = align_to_injection(&baseline, &current, injected);
        assert_eq!(a, injected);
        assert_eq!(b, "请你看一看 Peterburg 有没有成功把这个问题解决。");
        assert!(!b.contains('─'), "分隔线必须被排除在外：{b:?}");

        // 「Peter Berg」→「Peterburg」：删空格、删 B、增 b 增 u ⇒ 一个词量级的改动。
        let stats = analyze_modification(&a, &b);
        assert!(!stats.is_large);
        assert!(stats.changed <= 8, "changed={}", stats.changed);
    }

    #[test]
    fn injection_anchor_degrades_gracefully() {
        let injected = "切换到跟目录再执行";

        // 输入框里只有这一句：锚点为空 ⇒ 原样返回，行为与对齐前一致。
        let (a, b) = align_to_injection(injected, "切换到根目录再执行", injected);
        assert_eq!(a, injected);
        assert_eq!(b, "切换到根目录再执行");

        // 注入文本压根不在基线里（理论上不会发生，防御性）⇒ 原样返回。
        let (a, b) = align_to_injection("毫不相干的内容", "毫不相干的内容改了", injected);
        assert_eq!(a, "毫不相干的内容");
        assert_eq!(b, "毫不相干的内容改了");

        // 锚点在提交后的文本里消失了（终端清屏）⇒ 原样返回，交给后续闸门处理。
        let baseline = format!("{}$ {injected}", "一段足够长的历史输出内容".repeat(3));
        let (a, b) = align_to_injection(&baseline, "全新的屏幕内容", injected);
        assert_eq!(a, baseline);
        assert_eq!(b, "全新的屏幕内容");
    }

    #[test]
    fn injection_alignment_survives_repeated_prompts() {
        // shell prompt 在缓冲区里反复出现，且比句子本身还长——用双向相似度会被稀释到
        // 门槛以下，用覆盖率才认得出来。
        let injected = "跑一下这个脚本";
        let prompt = "lorne@mac openless % ";
        let baseline = format!("{prompt}上一条命令\n{prompt}{injected}");
        let current = format!("{prompt}上一条命令\n{prompt}跑一下那个脚本");

        let (a, b) = align_to_injection(&baseline, &current, injected);
        assert_eq!(a, format!("{prompt}{injected}"));
        assert_eq!(b, format!("{prompt}跑一下那个脚本"));
        // 定位到的是最后一行，不是「上一条命令」那行。
        assert!(!b.contains("上一条命令"));

        // prompt 比句子本身还长，但它在两侧对称出现 ⇒ 完全不进变更量，
        // 只剩「这→那」一个字。这正是 zsh 长 prompt 曾把编辑顶成
        // `changed_over_2x` 的那个坑。
        let stats = analyze_modification(&a, &b);
        assert!(!stats.is_large, "reason={:?}", stats.reason);
        assert_eq!(stats.added, 1);
        assert_eq!(stats.removed, 1);
    }

    #[test]
    fn lcs_len_basic() {
        let a: Vec<char> = "abcde".chars().collect();
        let b: Vec<char> = "ace".chars().collect();
        assert_eq!(lcs_len(&a, &b), 3);
        assert_eq!(lcs_len(&[], &b), 0);
    }
}
