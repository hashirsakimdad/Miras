"use client";

import type { Field } from "@/lib/schemas";

type Props = {
  fields: Field[];
  selectedId: string | null;
  onSelect: (fieldId: string) => void;
  imageWidth?: number;
  imageHeight?: number;
};

export default function FieldOverlay({
  fields,
  selectedId,
  onSelect,
  imageWidth = 640,
  imageHeight = 860,
}: Props) {
  return (
    <div className="pointer-events-none absolute inset-0">
      {fields.map((field) => {
        const [x, y, w, h] = field.bbox;
        const left = `${(x / imageWidth) * 100}%`;
        const top = `${(y / imageHeight) * 100}%`;
        const width = `${(w / imageWidth) * 100}%`;
        const height = `${(h / imageHeight) * 100}%`;
        const selected = field.id === selectedId;
        const border =
          field.flag === "math_error"
            ? "border-danger"
            : field.flag === "illegible"
              ? "border-danger border-dashed"
              : field.flag === "reconstructed"
                ? "border-amber"
                : field.flag === "unsure"
                  ? "border-amber border-dashed"
                  : "border-transparent";
        return (
          <button
            key={field.id}
            type="button"
            aria-label={`Select field ${field.id}`}
            onClick={() => onSelect(field.id)}
            className={[
              "pointer-events-auto absolute border-2 bg-transparent transition-soft",
              border,
              selected ? "ring-2 ring-fg ring-offset-1" : "",
            ].join(" ")}
            style={{ left, top, width, height }}
          />
        );
      })}
    </div>
  );
}
