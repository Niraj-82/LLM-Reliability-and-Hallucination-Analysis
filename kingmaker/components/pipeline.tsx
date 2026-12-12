import { CircleDot, FileSearch, ScanEye } from "lucide-react";

const STAGES = [
  {
    icon: FileSearch,
    step: "01",
    title: "Pre-generation",
    tag: "our layer",
    highlight: true,
    question: "Is the evidence there — and is it findable?",
    body: "We assemble the context ourselves, then measure it. Coverage, top-1 gap, signal-to-noise and evidence position produce a risk score with the model still idle.",
  },
  {
    icon: CircleDot,
    step: "02",
    title: "Generation",
    tag: "instrumented",
    highlight: false,
    question: "How sure did the model sound writing it?",
    body: "Token log-probabilities give perplexity and the weakest link in the sentence. Useful — but a fluent hallucination scores calm, so it never travels alone.",
  },
  {
    icon: ScanEye,
    step: "03",
    title: "Verification",
    tag: "NLI",
    highlight: false,
    question: "Does the answer match the evidence?",
    body: "Claims are split into atomic statements and checked for entailment or contradiction against the sources. Everything the field already does — as the last step, not the only one.",
  },
];

export function Pipeline() {
  return (
    <section id="pipeline" className="border-t border-border/60 py-24">
      <div className="mx-auto w-full max-w-6xl px-6">
        <div className="max-w-2xl">
          <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">
            The pipeline
          </p>
          <h2 className="mt-3 text-balance text-3xl font-semibold tracking-tight sm:text-4xl">
            Everyone checks step three. We start at step one.
          </h2>
          <p className="mt-4 text-pretty leading-7 text-muted-foreground">
            A hallucination is a model answering from its weights instead of
            from your evidence. That failure is decided while the prompt is
            being built — long before there is an answer to grade.
          </p>
        </div>

        <div className="mt-12 grid gap-4 lg:grid-cols-3">
          {STAGES.map((s) => (
            <article
              key={s.step}
              className={[
                "relative flex flex-col rounded-2xl border p-6 transition-colors",
                s.highlight
                  ? "border-emerald-400/30 bg-emerald-400/[0.04]"
                  : "border-border bg-card/50",
              ].join(" ")}
            >
              <div className="flex items-center justify-between">
                <s.icon
                  className={
                    s.highlight
                      ? "size-5 text-emerald-400"
                      : "size-5 text-muted-foreground"
                  }
                />
                <span
                  className={[
                    "rounded-full px-2 py-0.5 font-mono text-[11px]",
                    s.highlight
                      ? "bg-emerald-400/10 text-emerald-400 ring-1 ring-emerald-400/25"
                      : "bg-muted text-muted-foreground",
                  ].join(" ")}
                >
                  {s.tag}
                </span>
              </div>

              <p className="mt-6 font-mono text-xs text-muted-foreground">
                {s.step}
              </p>
              <h3 className="mt-1 text-lg font-medium tracking-tight">
                {s.title}
              </h3>
              <p className="mt-3 text-sm font-medium text-foreground/90">
                {s.question}
              </p>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">
                {s.body}
              </p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
