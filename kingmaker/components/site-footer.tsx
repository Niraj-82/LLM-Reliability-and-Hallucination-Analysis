import { ShieldCheck } from "lucide-react";

export function SiteFooter() {
  return (
    <footer className="border-t border-border/60">
      <div className="mx-auto flex w-full max-w-6xl flex-col items-center justify-between gap-4 px-6 py-10 text-sm text-muted-foreground sm:flex-row">
        <div className="flex items-center gap-2">
          <ShieldCheck className="size-4" />
          <span className="text-foreground">Kingmaker</span>
          <span>— context-first hallucination detection</span>
        </div>
        <p className="font-mono text-xs">
          TCS Tech Day · Fr. C. Rodrigues Institute of Technology · P6
        </p>
      </div>
    </footer>
  );
}
