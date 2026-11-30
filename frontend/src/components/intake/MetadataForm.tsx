"use client";

import { Input } from "@/components/ui/Input";
import Card from "@/components/ui/Card";

export type BatchMeta = {
  mauza: string;
  tehsil: string;
  year: string;
  jamabandiNo: string;
};

type Props = {
  value: BatchMeta;
  onChange: (value: BatchMeta) => void;
};

export default function MetadataForm({ value, onChange }: Props) {
  function patch(key: keyof BatchMeta, next: string) {
    onChange({ ...value, [key]: next });
  }

  return (
    <Card className="p-4">
      <h2 className="mb-3 text-[16px] font-semibold">Batch metadata</h2>
      <div className="grid gap-3 sm:grid-cols-2">
        <Input label="Mauza" value={value.mauza} onChange={(e) => patch("mauza", e.target.value)} />
        <Input label="Tehsil" value={value.tehsil} onChange={(e) => patch("tehsil", e.target.value)} />
        <Input
          label="Register year"
          value={value.year}
          onChange={(e) => patch("year", e.target.value)}
          placeholder="1968-69"
        />
        <Input
          label="Jamabandi no."
          value={value.jamabandiNo}
          onChange={(e) => patch("jamabandiNo", e.target.value)}
          hint="Printed on the basta cover"
        />
      </div>
    </Card>
  );
}
