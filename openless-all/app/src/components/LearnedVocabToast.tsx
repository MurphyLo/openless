// LearnedVocabToast — 听写纠错自动学习到新词条时的提示条，带「撤销」。
//
// 为什么不复用 SavedToast：那个 pill 是 `pointerEvents: 'none'` 的纯提示，
// 0.8s 就收回，放不下一个需要点击的撤销按钮。自动加词是「系统替用户做了决定」，
// 必须给一个不用翻页就能反悔的出口，停留时间也得长得多。
//
// 挂两处：主窗口（FloatingShell）和胶囊窗口。**胶囊那份才是主力**——自动学词发生在
// 用户正埋头在别的 app 里打字的时候，主窗口那会儿几乎必然是收起的，只挂主窗口等于
// 没有提示。胶囊是 always-on-top 且不抢焦点，是这一刻唯一看得见的表面。
//
// 两处同时挂不会重复弹：它们是各自独立的 webview，各自只负责自己窗口里的那一份。

import { AnimatePresence, motion } from 'framer-motion';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { dismissVocabToastCapsule, isTauri, removeVocab } from '../lib/ipc';

/** 提示条停留时长。要够用户读完词、判断对错、伸手点撤销。 */
const VISIBLE_MS = 9000;

interface LearnedWord {
  id: string;
  phrase: string;
}

interface LearnedVocabToastProps {
  /** 胶囊窗口里的那一份：额外负责在提示结束后把胶囊窗口收起来。 */
  inCapsule?: boolean;
}

export function LearnedVocabToast({ inCapsule = false }: LearnedVocabToastProps = {}) {
  const { t } = useTranslation();
  const [word, setWord] = useState<LearnedWord | null>(null);
  const timerRef = useRef<number | undefined>(undefined);

  // 收起胶囊窗口。只有胶囊那份该调——主窗口那份收胶囊会把别人的窗口关掉。
  const closeCapsule = useCallback(() => {
    if (!inCapsule || !isTauri) return;
    dismissVocabToastCapsule().catch(err => {
      console.error('[vocab] hide capsule after toast failed', err);
    });
  }, [inCapsule]);

  const dismiss = useCallback(() => {
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    timerRef.current = undefined;
    setWord(null);
    closeCapsule();
  }, [closeCapsule]);

  useEffect(() => {
    if (!isTauri) return;
    let cancelled = false;
    let unlisten: (() => void) | undefined;
    (async () => {
      const { listen } = await import('@tauri-apps/api/event');
      const handle = await listen<LearnedWord>('vocab:word-learned', event => {
        if (!event.payload?.id || !event.payload?.phrase) return;
        // 连续学到两个词时后一个直接顶掉前一个：排队会让提示与操作严重脱节。
        if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
        setWord({ id: event.payload.id, phrase: event.payload.phrase });
        timerRef.current = window.setTimeout(() => {
          setWord(null);
          closeCapsule();
        }, VISIBLE_MS);
      });
      if (cancelled) handle();
      else unlisten = handle;
    })();
    return () => {
      cancelled = true;
      unlisten?.();
      if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    };
  }, [closeCapsule]);

  const onUndo = async () => {
    if (!word) return;
    const { id } = word;
    dismiss();
    try {
      await removeVocab(id);
      // 词汇表页面订阅了 vocab:updated；这里补一发让它立刻反映撤销结果。
      window.dispatchEvent(new CustomEvent('openless:vocab-locally-changed'));
    } catch (err) {
      console.error('[vocab] undo auto-learned entry failed', err);
    }
  };

  return (
    <AnimatePresence>
      {word && (
        <motion.div
          role="status"
          initial={
            inCapsule
              ? { opacity: 0, y: 12, filter: 'blur(8px)' }
              : { opacity: 0, x: '120%', filter: 'blur(8px)' }
          }
          animate={
            inCapsule
              ? { opacity: 1, y: 0, filter: 'blur(0px)' }
              : { opacity: 1, x: 0, filter: 'blur(0px)' }
          }
          exit={
            inCapsule
              ? { opacity: 0, y: 12, filter: 'blur(4px)' }
              : { opacity: 0, x: '120%', filter: 'blur(4px)' }
          }
          transition={{ type: 'spring', damping: 20, stiffness: 260 }}
          style={{
            position: 'fixed',
            // 胶囊窗口是 460×180 的透明浮层，提示居中贴底，落在录音光条平时的位置；
            // 主窗口那份维持右上角，不与内容抢地方。
            ...(inCapsule
              ? {
                  left: '50%',
                  bottom: 46,
                  transform: 'translateX(-50%)',
                }
              : { top: 20, right: 28 }),
            zIndex: 99999,
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            maxWidth: 360,
            padding: '7px 8px 7px 13px',
            borderRadius: 999,
            border: '0.5px solid rgba(37,99,235,0.16)',
            background: 'rgba(239,244,255,0.94)',
            color: '#2563eb',
            fontSize: 11.5,
            fontWeight: 600,
            lineHeight: 1.5,
            boxShadow: '0 4px 12px -8px rgba(37,99,235,.26)',
            backdropFilter: 'blur(12px) saturate(160%)',
            WebkitBackdropFilter: 'blur(12px) saturate(160%)',
          }}
        >
          <span
            style={{
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            }}
          >
            {t('vocab.learned.toast', { phrase: word.phrase })}
          </span>
          <button
            type="button"
            onClick={() => void onUndo()}
            style={{
              flexShrink: 0,
              padding: '3px 10px',
              borderRadius: 999,
              border: 0,
              background: 'rgba(37,99,235,0.12)',
              color: '#2563eb',
              fontSize: 11,
              fontWeight: 600,
              fontFamily: 'inherit',
              cursor: 'default',
            }}
          >
            {t('vocab.learned.undo')}
          </button>
          <button
            type="button"
            onClick={dismiss}
            aria-label={t('common.close')}
            style={{
              flexShrink: 0,
              width: 16,
              height: 16,
              padding: 0,
              border: 0,
              borderRadius: 999,
              background: 'transparent',
              color: '#2563eb',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'default',
            }}
          >
            <svg width="8" height="8" viewBox="0 0 8 8">
              <path d="M1 1l6 6M7 1l-6 6" stroke="currentColor" strokeWidth="1.4" />
            </svg>
          </button>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
