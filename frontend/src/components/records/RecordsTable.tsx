"use client";

import { useRouter } from "next/navigation";
import type { LandRecord } from "@/lib/schemas";
import StatusText from "@/components/ui/StatusText";

type Props = {
  rows: LandRecord[];
  page: number;
  pageSize: number;
  total: number;
  onPage: (page: number) => void;
};

export default function RecordsTable({ rows, page, pageSize, total, onPage }: Props) {
  const router = useRouter();
  const start = page * pageSize;
  const slice = rows.slice(start, start + pageSize);
  const pages = Math.max(1, Math.ceil(total / pageSize));

  if (total === 0) {
    return (
      <div className="rounded-[12px] border border-line bg-surface px-6 py-16 text-center text-sm text-muted">
        No records match these filters.
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-[12px] border border-line bg-surface">
      <div className="overflow-x-auto">
        <table className="min-w-full text-left text-sm">
          <thead>
            <tr className="border-b border-line bg-surface-muted">
              <th className="px-3 py-2.5 font-medium">Mauza</th>
              <th className="px-3 py-2.5 font-medium">Khewat</th>
              <th className="px-3 py-2.5 font-medium">Owner</th>
              <th className="px-3 py-2.5 font-medium">Year</th>
              <th className="px-3 py-2.5 font-medium">Status</th>
              <th className="px-3 py-2.5 font-medium">Clerk</th>
              <th className="px-3 py-2.5 font-medium">Scan hash</th>
            </tr>
          </thead>
          <tbody>
            {slice.map((row) => (
              <tr
                key={row.id}
                className="cursor-pointer border-b border-line transition-soft last:border-0 hover:bg-surface-muted"
                onClick={() => router.push(`/review/${row.pageId}`)}
              >
                <td className="px-3 py-3">{row.mauza}</td>
                <td className="px-3 py-3 tabular">{row.khewat}</td>
                <td className="px-3 py-3 text-right font-urdu" dir="rtl">
                  {row.owner}
                </td>
                <td className="px-3 py-3 tabular">{row.year}</td>
                <td className="px-3 py-3">
                  <StatusText status={row.status} />
                </td>
                <td className="px-3 py-3">{row.clerk}</td>
                <td className="px-3 py-3 tabular text-muted">
                  {row.scanSha256.slice(0, 10)}…
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex items-center justify-between border-t border-line px-4 py-3 text-[12px] text-muted">
        <span>
          Showing {Math.min(total, start + 1)}-{Math.min(total, start + pageSize)} of {total}
        </span>
        <div className="flex gap-2">
          <button
            type="button"
            disabled={page <= 0}
            className="min-h-9 rounded-[8px] border border-line px-3 disabled:opacity-40"
            onClick={() => onPage(page - 1)}
          >
            Prev
          </button>
          <span className="flex min-h-9 items-center tabular">
            {page + 1} / {pages}
          </span>
          <button
            type="button"
            disabled={page + 1 >= pages}
            className="min-h-9 rounded-[8px] border border-line px-3 disabled:opacity-40"
            onClick={() => onPage(page + 1)}
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
}
