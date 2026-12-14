"use client";

import { useRouter } from "next/navigation";
import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import ChecksList from "@/components/review/ChecksList";
import GlyphDiff from "@/components/review/GlyphDiff";
import type { Field, Page } from "@/lib/schemas";
import { useReviewStore } from "@/lib/store";

type Props = {
  page: Page;
  field: Field | null;
  index: number;
  total: number;
};

export default function Inspector({ page, field, index, total }: Props) {
  const router = useRouter();
  const finals = useReviewStore((s) => s.finals);
  const setFinal = useReviewStore((s) => s.setFinal);
  const approve = useReviewStore((s) => s.approve);
  const flag = useReviewStore((s) => s.flag);
  const fieldIds = useReviewStore((s) => s.fieldIds);
  const currentIndex = useReviewStore((s) => s.currentIndex);

  if (!field) {
    return (
      <Card className="p-4">
        <p className="text-sm text-muted">No flagged fields on this page.</p>
        <Button
          className="mt-4 w-full"
          onClick={() => router.push(`/review/${page.id}/signoff`)}
        >
          Continue to sign-off
        </Button>
      </Card>
    );
  }

  const value = finals[field.id] ?? "";

  function onApprove() {
    const atLast = currentIndex >= fieldIds.length - 1;
    approve(field!.id);
    if (atLast) router.push(`/review/${page.id}/signoff`);
  }

  return (
    <Card className="flex h-full flex-col overflow-hidden">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <p className="text-sm font-semibold">
          Field {index + 1} of {total}
        </p>
        <p className="text-[12px] text-muted tabular">J / K to move</p>
      </div>
      <div className="space-y-4 overflow-y-auto p-4">
        <GlyphDiff
          field={field}
          rawSrc={page.images.raw}
          restoredSrc={page.images.restored}
          imageWidth={page.size?.width}
          imageHeight={page.size?.height}
        />
        <label className="block space-y-1.5">
          <span className="text-sm text-fg">Final value</span>
          <input
            dir="rtl"
            className="min-h-11 w-full rounded-[8px] border border-line bg-surface px-3 font-urdu text-sm"
            value={value}
            onChange={(e) => setFinal(field.id, e.target.value)}
            placeholder={
              field.flag === "illegible" ? "[ILLEGIBLE - MANUAL ENTRY REQUIRED]" : undefined
            }
          />
        </label>
        <div className="flex gap-2">
          <Button variant="outline" onClick={() => flag(field.id)}>
            Flag
          </Button>
          <Button wide onClick={onApprove}>
            Approve
          </Button>
        </div>
        <div>
          <h3 className="mb-2 text-[16px] font-semibold">Checks</h3>
          <ChecksList page={page} />
        </div>
      </div>
    </Card>
  );
}
