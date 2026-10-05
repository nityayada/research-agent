"use client";

import { useParams } from "next/navigation";
import PaperSidebar from "@/components/PaperSidebar";

export default function ResearchLayout({ children }: LayoutProps<"/research/[id]">) {
  const params = useParams<{ id: string }>();
  const id = params.id;

  return (
    <div className="mx-auto flex w-full max-w-app-shell flex-col lg:flex-row">
      <PaperSidebar researchId={id} />
      <div className="min-w-0 flex-1 px-5 py-8 sm:px-8 lg:py-12">{children}</div>
    </div>
  );
}