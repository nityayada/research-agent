"use client";

import { useParams } from "next/navigation";
import PaperSidebar from "@/components/PaperSidebar";

export default function ResearchLayout({ children }: LayoutProps<"/research/[id]">) {
  const params = useParams<{ id: string }>();
  const id = params.id;

  return (
    <div className="mx-auto flex max-w-7xl gap-6 px-4 py-6 sm:px-6">
      <PaperSidebar researchId={id} />
      <div className="min-w-0 flex-1 py-2">{children}</div>
    </div>
  );
}