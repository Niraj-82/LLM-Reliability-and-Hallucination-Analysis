const SIGNALS = [
  {
    name: "Coverage",
    formula: "max(sim)",
    plain: "Is the answer in the box at all?",
    body: "The single best similarity score across retrieved chunks. 0.89 means something in there genuinely matches. 0.00 means whatever comes out is memory, not evidence.",
  },
  {
    name: "Top-1 gap",
    formula: "sim₁ − sim₂",
    plain: "Does one chunk clearly win?",
    body: "A sharp peak means you found the answer. A flat spread — 0.62, 0.61, 0.60 — means everything is vaguely on-topic and nothing answers the question. That is distractor soup.",
  },
  {
    name: "Signal-to-noise",
    formula: "Σ(simᵢ·wᵢ) / Σwᵢ",
    plain: "How much of what I sent is worth reading?",
    body: "Average relevance per token. Retrieve four chunks and the good one is a quarter of the prompt. Retrieve twenty and it is five percent. This is the number that catches over-stuffing.",
  },
  {
    name: "Position",
    formula: "index / (k−1)",
    plain: "Where did I put the good one?",
    body: "Front or back, it gets read. Middle, it gets skimmed. Evidence at depth 0.55 of a twenty-chunk prompt is sitting in the part models attend to least.",
  },
];

export function Signals() {
  return (
    <section id="signals" className="border-t border-border/60 py-24">
      <div className="mx-auto w-full max-w-6xl px-6">
        <div className="max-w-2xl">
          <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">
            The signals
          </p>
          <h2 className="mt-3 text-balance text-3xl font-semibold tracking-tight sm:text-4xl">
            Four numbers, all readable before generation.
          </h2>
          <p className="mt-4 text-pretty leading-7 text-muted-foreground">
            None of them need the answer. Every one of them is inspectable on
            its own, which is more than a single black-box confidence score
            will ever give you.
          </p>
        </div>

        <div className="mt-12 grid gap-px overflow-hidden rounded-2xl border border-border bg-border sm:grid-cols-2">
          {SIGNALS.map((s) => (
            <div key={s.name} className="bg-card p-7">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-lg font-medium tracking-tight">{s.name}</h3>
                <code className="rounded bg-muted px-2 py-0.5 font-mono text-xs text-muted-foreground">
                  {s.formula}
                </code>
              </div>
              <p className="mt-3 text-sm font-medium text-foreground/90">
                {s.plain}
              </p>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">
                {s.body}
              </p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
