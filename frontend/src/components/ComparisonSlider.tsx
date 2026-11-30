"use client";

import { useMemo, useRef, useState } from "react";
import { imageUrl, type ImageKind } from "@/lib/api";

const KINDS: { id: ImageKind; label: string }[] = [
  { id: "raw", label: "Raw" },
  { id: "mask", label: "Mask" },
  { id: "restored", label: "Restored" },
  { id: "overlay", label: "Overlay" },
];

type Props = {
  docId: string;
  highlight?: { x: number; y: number; w: number; h: number } | null;
  pageWidth?: number;
  pageHeight?: number;
};

export default function ComparisonSlider({
  docId,
  highlight,
  pageWidth = 1,
  pageHeight = 1,
}: Props) {
  const [left, setLeft] = useState<ImageKind>("raw");
  const [right, setRight] = useState<ImageKind>("overlay");
  const [pos, setPos] = useState(50);
  const dragging = useRef(false);
  const box = useRef<HTMLDivElement>(null);

  const leftSrc = useMemo(() => imageUrl(docId, left), [docId, left]);
  const rightSrc = useMemo(() => imageUrl(docId, right), [docId, right]);

  function setFromClientX(clientX: number) {
    const el = box.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPos(Math.min(98, Math.max(2, pct)));
  }

  const highlightStyle =
    highlight && pageWidth > 0 && pageHeight > 0
      ? {
          left: `${(highlight.x / pageWidth) * 100}%`,
          top: `${(highlight.y / pageHeight) * 100}%`,
          width: `${(highlight.w / pageWidth) * 100}%`,
          height: `${(highlight.h / pageHeight) * 100}%`,
        }
      : null;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2">
        {KINDS.map((k) => (
          <button
            key={`L-${k.id}`}
            type="button"
            onClick={() => setLeft(k.id)}
            className={`rounded px-2.5 py-1 text-xs font-medium ${
              left === k.id
                ? "bg-[var(--ink)] text-white"
                : "bg-white text-[var(--muted)] ring-1 ring-[var(--line)]"
            }`}
          >
            L: {k.label}
          </button>
        ))}
        <span className="self-center text-[var(--line)]">|</span>
        {KINDS.map((k) => (
          <button
            key={`R-${k.id}`}
            type="button"
            onClick={() => setRight(k.id)}
            className={`rounded px-2.5 py-1 text-xs font-medium ${
              right === k.id
                ? "bg-[var(--accent)] text-white"
                : "bg-white text-[var(--muted)] ring-1 ring-[var(--line)]"
            }`}
          >
            R: {k.label}
          </button>
        ))}
      </div>

      <div
        ref={box}
        className="relative aspect-[3/4] w-full overflow-hidden rounded-md bg-[#2a3340] ring-1 ring-[var(--line)] select-none"
        onPointerDown={(e) => {
          dragging.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          setFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (dragging.current) setFromClientX(e.clientX);
        }}
        onPointerUp={() => {
          dragging.current = false;
        }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={rightSrc}
          alt={right}
          className="absolute inset-0 h-full w-full object-contain"
          draggable={false}
        />
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={leftSrc}
            alt={left}
            className="absolute inset-0 h-full w-full object-contain"
            draggable={false}
          />
        </div>
        <div className="absolute inset-y-0 w-0.5 bg-white/90 shadow" style={{ left: `${pos}%` }}>
          <div className="absolute top-1/2 left-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white text-xs text-[var(--ink)] shadow">
            ⟷
          </div>
        </div>
        {highlightStyle ? (
          <div
            className="pointer-events-none absolute border-2 border-[#0f6b5c] bg-[#0f6b5c]/15"
            style={highlightStyle}
          />
        ) : null}
      </div>
    </div>
  );
}
