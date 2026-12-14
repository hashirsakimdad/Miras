"use client";

import { MagnifyingGlassMinus, MagnifyingGlassPlus } from "@phosphor-icons/react";
import { useRef, useState } from "react";
import FieldOverlay from "@/components/review/FieldOverlay";
import type { Field } from "@/lib/schemas";
import Button from "@/components/ui/Button";

type Props = {
  src: string;
  width?: number;
  height?: number;
  fields: Field[];
  selectedId: string | null;
  onSelect: (fieldId: string) => void;
};

export default function ImageViewer({ src, width, height, fields, selectedId, onSelect }: Props) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);

  return (
    <div className="relative overflow-hidden rounded-[12px] border border-line bg-viewer-bg">
      <div className="absolute top-3 right-3 z-10 flex gap-1">
        <Button
          variant="outline"
          className="!min-h-9 !px-2"
          aria-label="Zoom out"
          onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.15).toFixed(2))))}
        >
          <MagnifyingGlassMinus size={16} weight="regular" />
        </Button>
        <Button
          variant="outline"
          className="!min-h-9 !px-2"
          aria-label="Zoom in"
          onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.15).toFixed(2))))}
        >
          <MagnifyingGlassPlus size={16} weight="regular" />
        </Button>
      </div>
      <div
        className="relative h-[min(70vh,720px)] cursor-grab active:cursor-grabbing"
        onWheel={(e) => {
          e.preventDefault();
          const delta = e.deltaY > 0 ? -0.08 : 0.08;
          setZoom((z) => Math.min(2.5, Math.max(0.6, Number((z + delta).toFixed(2)))));
        }}
        onPointerDown={(e) => {
          drag.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (!drag.current) return;
          setPan({
            x: drag.current.panX + (e.clientX - drag.current.x),
            y: drag.current.panY + (e.clientY - drag.current.y),
          });
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
      >
        <div
          className="absolute inset-0 flex items-center justify-center"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: "center center",
          }}
        >
          <div className="relative">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={src} alt="Register page" className="max-h-[min(70vh,720px)] select-none" draggable={false} />
            <FieldOverlay
              fields={fields}
              selectedId={selectedId}
              onSelect={onSelect}
              imageWidth={width}
              imageHeight={height}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
