import Link from "next/link";
import { ArrowRight, Github, TriangleAlert } from "lucide-react";

import { Button } from "@/components/ui/button";

/** Chunks as they sit in the assembled prompt, left to right. */
const TAPE = [
  { w: 5, kind: "noise" },
  { w: 4, kind: "noise" },
  { w: 6, kind: "noise" },
  { w: 5, kind: "noise" },
  { w: 7, kind: "noise" },
  { w: 4, kind: "noise" },
  { w: 6, kind: "gold" },
  { w: 5, kind: "noise" },
  { w: 4, kind: "noise" },
  { w: 6, kind: "noise" },
  { w: 5, kind: "noise" },
  { w: 4, kind: "noise" },
] as const;

export function Hero() {
  return (
    <section className="relative isolate overflow-hidden">
      {/* backdrop */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(60%_50%_at_50%_0%,color-mix(in_oklch,var(--foreground)_9%,transparent),transparent_70%)]"
      />
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 -z-10 [mask-image:radial-gradient(70%_50%_at_50%_0%,black,transparent)] bg-[linear-gradient(to_right,color-mix(in_oklch,var(--foreground)_7%,transparent)_1px,transparent_1px),linear-gradient(to_bottom,color-mix(in_oklch,var(--foreground)_7%,transparent)_1px,transparent_1px)] bg-[size:56px_56px]"
      />

      <div className="mx-auto w-full max-w-6xl px-6 pt-20 pb-24 sm:pt-28">
        <div className="mx-auto max-w-3xl text-center">
          <span className="inline-flex items-center gap-2 rounded-full border border-border bg-card/60 px-3 py-1 text-xs font-medium text-muted-foreground backdrop-blur">
            <span className="size-1.5 rounded-full bg-emerald-400" />
            Responsible Enterprise AI · Problem P6
          </span>

          <h1 className="mt-6 text-balance font-semibold tracking-tight text-4xl leading-[1.1] sm:text-6xl">
            Catch hallucinations{" "}
            <span className="bg-gradient-to-br from-foreground to-muted-foreground bg-clip-text text-transparent">
              before the model writes a word.
            </span>
          </h1>

          <p className="mx-auto mt-6 max-w-2xl text-pretty text-base leading-7 text-muted-foreground sm:text-lg">
            Every other checker grades the answer after it exists. Kingmaker
            audits the <span className="text-foreground">context window</span> —
            coverage, signal-to-noise and evidence position — and returns a
            reliability tag before generation even starts.
          </p>

          <div className="mt-9 flex flex-col items-center justify-center gap-3 sm:flex-row">
            <Button
              render={<Link href="#pipeline" />}
              nativeButton={false}
              size="lg"
              className="h-11 rounded-full px-6 text-sm"
            >
              See how it works
              <ArrowRight className="size-4" />
            </Button>
            <Button
              render={<Link href="#proof" />}
              nativeButton={false}
              size="lg"
              variant="outline"
              className="h-11 rounded-full px-6 text-sm"
            >
              <Github className="size-4" />
              Read the evidence
            </Button>
          </div>
        </div>

        {/* signature graphic: the context tape */}
        <div className="mx-auto mt-16 max-w-4xl rounded-2xl border border-border bg-card/70 p-5 shadow-2xl shadow-black/20 backdrop-blur sm:p-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
              <span className="text-foreground">prompt</span>
              <span>·</span>
              <span>k=20</span>
              <span>·</span>
              <span>280 tokens</span>
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-400/10 px-2.5 py-1 font-mono text-xs font-medium text-amber-400 ring-1 ring-amber-400/25">
              <TriangleAlert className="size-3" />
              risk 0.54 · needs verification
            </span>
          </div>

          {/* tape */}
          <div className="relative mt-5">
            <div
              aria-hidden
              className="absolute inset-y-0 left-1/4 right-1/4 rounded-md bg-red-500/[0.07] ring-1 ring-inset ring-red-500/20"
            />
            <div className="relative flex h-14 items-stretch gap-1">
              {TAPE.map((c, i) => (
                <div
                  key={i}
                  style={{ flexGrow: c.w }}
                  className={
                    c.kind === "gold"
                      ? "rounded-md bg-emerald-400/80 ring-1 ring-emerald-300/50"
                      : "rounded-md bg-muted-foreground/15"
                  }
                />
              ))}
            </div>
          </div>

          <div className="mt-2 flex justify-between font-mono text-[11px] text-muted-foreground">
            <span>start</span>
            <span className="text-red-400/80">dead zone — models skim here</span>
            <span>end</span>
          </div>

          <div className="mt-6 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-border bg-border sm:grid-cols-4">
            <Stat label="coverage" value="0.89" tone="ok" />
            <Stat label="top-1 gap" value="0.28" tone="ok" />
            <Stat label="SNR" value="0.48" tone="warn" />
            <Stat label="position" value="MIDDLE" tone="bad" />
          </div>

          <p className="mt-5 text-sm leading-6 text-muted-foreground">
            <span className="text-foreground">The evidence is right there</span>{" "}
            — coverage 0.89, exactly as in a passing run. It is simply buried
            under nineteen distractors, in the third of the prompt models read
            least. Nothing downstream can see that.
          </p>
        </div>
      </div>
    </section>
  );
}

function Stat({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone: "ok" | "warn" | "bad";
}) {
  const toneClass =
    tone === "ok"
      ? "text-emerald-400"
      : tone === "warn"
        ? "text-amber-400"
        : "text-red-400";

  return (
    <div className="bg-card px-4 py-3">
      <div className="font-mono text-[11px] uppercase tracking-wide text-muted-foreground">
        {label}
      </div>
      <div className={`mt-1 font-mono text-lg font-medium ${toneClass}`}>
        {value}
      </div>
    </div>
  );
}
