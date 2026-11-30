"use client";

import { create } from "zustand";
import type { Field, FieldFlag } from "@/lib/schemas";

export type FieldDecision = "approved" | "edited" | "flagged" | "manual";

type ReviewState = {
  pageId: string | null;
  fieldIds: string[];
  currentIndex: number;
  decisions: Record<string, FieldDecision>;
  finals: Record<string, string>;
  setPage: (pageId: string, fields: Field[]) => void;
  setCurrentIndex: (index: number) => void;
  selectField: (fieldId: string) => void;
  nextFlagged: () => void;
  prevFlagged: () => void;
  setFinal: (fieldId: string, value: string) => void;
  approve: (fieldId: string) => void;
  flag: (fieldId: string) => void;
  edit: (fieldId: string, value: string) => void;
  allFlaggedResolved: (fields: Field[]) => boolean;
  reset: () => void;
};

function flaggedIds(fields: Field[]): string[] {
  return fields.filter((f) => f.flag !== "ok").map((f) => f.id);
}

export function isFlagged(flag: FieldFlag): boolean {
  return flag !== "ok";
}

export const useReviewStore = create<ReviewState>((set, get) => ({
  pageId: null,
  fieldIds: [],
  currentIndex: 0,
  decisions: {},
  finals: {},
  setPage: (pageId, fields) => {
    const ids = flaggedIds(fields);
    const finals: Record<string, string> = {};
    for (const f of fields) {
      finals[f.id] =
        f.flag === "illegible" ? "" : (f.finalValue ?? f.restoredValue);
    }
    set({
      pageId,
      fieldIds: ids,
      currentIndex: 0,
      decisions: {},
      finals,
    });
  },
  setCurrentIndex: (index) => {
    const { fieldIds } = get();
    if (!fieldIds.length) return;
    set({ currentIndex: Math.max(0, Math.min(index, fieldIds.length - 1)) });
  },
  selectField: (fieldId) => {
    const { fieldIds } = get();
    const idx = fieldIds.indexOf(fieldId);
    if (idx >= 0) set({ currentIndex: idx });
  },
  nextFlagged: () => {
    const { currentIndex, fieldIds } = get();
    if (!fieldIds.length) return;
    set({ currentIndex: Math.min(currentIndex + 1, fieldIds.length - 1) });
  },
  prevFlagged: () => {
    const { currentIndex } = get();
    set({ currentIndex: Math.max(currentIndex - 1, 0) });
  },
  setFinal: (fieldId, value) =>
    set((s) => ({ finals: { ...s.finals, [fieldId]: value } })),
  approve: (fieldId) => {
    const { finals, fieldIds, currentIndex } = get();
    const value = finals[fieldId] ?? "";
    const decision =
      value.includes("ILLEGIBLE") || value.trim() === ""
        ? ("manual" as const)
        : ("approved" as const);
    set((s) => ({
      decisions: { ...s.decisions, [fieldId]: decision },
    }));
    if (currentIndex < fieldIds.length - 1) {
      set({ currentIndex: currentIndex + 1 });
    }
  },
  flag: (fieldId) =>
    set((s) => ({
      decisions: { ...s.decisions, [fieldId]: "flagged" },
    })),
  edit: (fieldId, value) =>
    set((s) => ({
      finals: { ...s.finals, [fieldId]: value },
      decisions: { ...s.decisions, [fieldId]: "edited" },
    })),
  allFlaggedResolved: (fields) => {
    const { decisions, finals } = get();
    return fields
      .filter((f) => f.flag !== "ok")
      .every((f) => {
        const d = decisions[f.id];
        if (!d || d === "flagged") return false;
        if (f.flag === "illegible") {
          const v = (finals[f.id] ?? "").trim();
          return v.length > 0 && !v.includes("ILLEGIBLE");
        }
        return true;
      });
  },
  reset: () =>
    set({
      pageId: null,
      fieldIds: [],
      currentIndex: 0,
      decisions: {},
      finals: {},
    }),
}));
