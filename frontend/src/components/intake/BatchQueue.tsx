import Link from "next/link";
import { ArrowRight } from "@phosphor-icons/react";
import type { BatchItem } from "@/lib/schemas";
import Card from "@/components/ui/Card";
import StatusText from "@/components/ui/StatusText";

type Props = {
  items: BatchItem[];
};

export default function BatchQueue({ items }: Props) {
  const ready = items.find((i) => i.status === "Ready to review" && i.pageId);

  return (
    <Card className="flex h-full flex-col">
      <div className="border-b border-line px-4 py-3">
        <h2 className="text-[16px] font-semibold">Batch queue</h2>
      </div>
      {items.length === 0 ? (
        <p className="px-4 py-10 text-center text-sm text-muted">No files in this batch yet.</p>
      ) : (
        <ul className="flex-1 divide-y divide-line">
          {items.map((item) => (
            <li key={item.id} className="flex items-center gap-3 px-4 py-3">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={item.thumbUrl}
                alt=""
                className="h-12 w-10 rounded-[6px] border border-line object-cover bg-viewer-bg"
              />
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium">{item.filename}</p>
                <p className="text-[12px] text-muted">
                  {item.sizeLabel} · {item.source}
                </p>
              </div>
              <StatusText status={item.status} />
            </li>
          ))}
        </ul>
      )}
      <div className="border-t border-line p-3">
        {ready?.pageId ? (
          <Link
            href={`/review/${ready.pageId}`}
            className="flex min-h-11 items-center justify-center gap-2 rounded-[8px] bg-fg px-3 text-sm font-medium text-white transition-soft hover:opacity-90"
          >
            Review ready pages
            <ArrowRight size={16} weight="regular" />
          </Link>
        ) : (
          <p className="py-2 text-center text-[12px] text-muted">Waiting for a page to finish…</p>
        )}
      </div>
    </Card>
  );
}
