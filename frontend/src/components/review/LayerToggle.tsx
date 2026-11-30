"use client";

import Segmented from "@/components/ui/Segmented";

export type Layer = "raw" | "restored" | "mask";

type Props = {
  value: Layer;
  onChange: (value: Layer) => void;
};

export default function LayerToggle({ value, onChange }: Props) {
  return (
    <Segmented
      ariaLabel="Image layer"
      value={value}
      onChange={onChange}
      options={[
        { value: "raw", label: "Raw" },
        { value: "restored", label: "Restored" },
        { value: "mask", label: "Mask" },
      ]}
    />
  );
}
