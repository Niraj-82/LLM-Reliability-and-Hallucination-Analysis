import Link from "next/link";
import { ShieldCheck } from "lucide-react";

import { Button } from "@/components/ui/button";

const NAV = [
  { href: "#pipeline", label: "Pipeline" },
  { href: "#signals", label: "Signals" },
  { href: "#proof", label: "Proof" },
];

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-50 border-b border-border/60 bg-background/70 backdrop-blur-xl">
      <div className="mx-auto flex h-14 w-full max-w-6xl items-center justify-between px-6">
        <Link href="/" className="flex items-center gap-2 font-medium">
          <ShieldCheck className="size-5" />
          <span className="tracking-tight">Kingmaker</span>
        </Link>

        <nav className="hidden items-center gap-7 text-sm text-muted-foreground sm:flex">
          {NAV.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              className="transition-colors hover:text-foreground"
            >
              {item.label}
            </Link>
          ))}
        </nav>

        <Button
          render={<Link href="#proof" />}
          nativeButton={false}
          size="sm"
          className="rounded-full px-4"
        >
          Try the lab
        </Button>
      </div>
    </header>
  );
}
