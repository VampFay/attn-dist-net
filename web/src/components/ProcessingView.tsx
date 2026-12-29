import {motion, useReducedMotion} from 'motion/react';
import {
  Activity,
  CircleDotDashed,
  FileCheck2,
  Layers3,
  Network,
  ScanLine,
  SplitSquareVertical,
} from 'lucide-react';
import {useEffect, useState} from 'react';
import type {HealthStatus} from '../types';

const PIPELINE_OPERATIONS = [
  {label: 'Input validation & pre-analytic QC', detail: 'Laplacian focus, blank-glass, and fold artifact checks', icon: Layers3},
  {label: 'HoVer-Attn ConvNeXtV2 inference', detail: 'Nuclei foreground, HV vector field, and 5-class logits', icon: Network},
  {label: 'Watershed instance reconstruction', detail: 'Peak detection and boundary-aware touching-nuclei split', icon: SplitSquareVertical},
  {label: 'XAI attribution & uncertainty triage', detail: 'Per-nucleus calibrated probabilities and Shannon entropy', icon: ScanLine},
  {label: 'Morphometry & export packaging', detail: 'CSV, QuPath GeoJSON, provenance ledger, and PDF report', icon: FileCheck2},
] as const;

interface ProcessingViewProps {
  caseId: string;
  fileName: string;
  imageUrl: string | null;
  health: HealthStatus | null;
}

export function ProcessingView({caseId, fileName, imageUrl, health}: ProcessingViewProps) {
  const [elapsedTenths, setElapsedTenths] = useState(0);
  const reduceMotion = useReducedMotion();

  useEffect(() => {
    const timer = window.setInterval(() => setElapsedTenths((value) => value + 1), 100);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <motion.div
      initial={{opacity: 0}}
      animate={{opacity: 1}}
      exit={{opacity: 0}}
      transition={{duration: reduceMotion ? 0 : 0.15}}
      className="absolute inset-0 flex items-center justify-center overflow-y-auto bg-[#0d0d0f] p-5 lg:p-8"
    >
      <div className="flex w-full max-w-5xl flex-col items-center justify-center gap-10 lg:flex-row lg:gap-16">
        <section className="w-full max-w-[400px] shrink-0 rounded-xl border border-white/10 bg-[#141417] p-6 shadow-2xl">
          <header className="mb-5 flex items-end justify-between gap-4">
            <div>
              <div className="mb-1.5 flex items-center gap-2 text-[11px] font-semibold uppercase text-neutral-400">
                <Layers3 className="h-3.5 w-3.5 text-[#56B4E9]" />
                Patch inference
              </div>
              <div className="tabular-nums font-mono text-3xl font-bold text-white">
                {(elapsedTenths / 10).toFixed(1)}s
              </div>
            </div>
            <div className="text-right">
              <div className="text-[10px] font-semibold uppercase text-neutral-400">Request state</div>
              <div className="mt-1 flex items-center justify-end gap-2 font-mono text-[11px] text-[#56B4E9]">
                <span className="status-pulse h-2 w-2 rounded-full bg-[#56B4E9]" />
                Running
              </div>
            </div>
          </header>

          <div className="relative aspect-square overflow-hidden rounded-lg border border-white/10 bg-black">
            {imageUrl ? (
              <img className="absolute inset-0 h-full w-full object-contain opacity-80" src={imageUrl} alt="Specimen under analysis" />
            ) : (
              <div className="absolute inset-0 flex items-center justify-center font-mono text-[11px] uppercase text-neutral-400">
                Preview unavailable
              </div>
            )}
            <div className="absolute inset-0 grid place-items-center bg-black/30">
              <div className="grid h-14 w-14 place-items-center rounded-full border border-[#56B4E9]/40 bg-[#0d0d0f]/85">
                <Activity className="status-pulse h-6 w-6 text-[#56B4E9]" />
              </div>
            </div>
          </div>

          <footer className="mt-5 grid grid-cols-2 gap-4 border-t border-white/10 pt-4 font-mono">
            <div>
              <span className="block text-[10px] uppercase text-neutral-400">Analysis ID</span>
              <strong className="mt-1 block truncate text-xs text-neutral-200">{caseId}</strong>
            </div>
            <div className="text-right">
              <span className="block text-[10px] uppercase text-neutral-400">Runtime</span>
              <strong className="mt-1 block text-xs text-[#009E73]">{health?.device ?? 'LOCAL'}</strong>
            </div>
            <div className="col-span-2 min-w-0">
              <span className="block text-[10px] uppercase text-neutral-400">Specimen file</span>
              <strong className="mt-1 block truncate text-xs text-neutral-300">{fileName}</strong>
            </div>
          </footer>
        </section>

        <section className="w-full max-w-xl">
          <div className="mb-6 flex items-center justify-between gap-4">
            <h1 className="text-xs font-semibold uppercase tracking-wider text-neutral-400">
              Server execution pipeline
            </h1>
            <span className="rounded border border-white/10 bg-[#141417] px-2.5 py-1 font-mono text-[10px] uppercase text-neutral-300">
              Atomic HTTP response
            </span>
          </div>
          <div className="space-y-4">
            {PIPELINE_OPERATIONS.map((step, idx) => {
              const Icon = step.icon;
              return (
                <motion.div
                  key={step.label}
                  initial={reduceMotion ? false : {opacity: 0, y: 6}}
                  animate={{opacity: 1, y: 0}}
                  transition={{duration: 0.16, delay: reduceMotion ? 0 : idx * 0.04}}
                  className="flex items-center gap-4 border-l border-white/15 py-1 pl-5"
                >
                  <div className="grid h-10 w-10 shrink-0 place-items-center rounded-lg border border-white/10 bg-[#141417] text-neutral-300">
                    <Icon className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-sm font-semibold text-neutral-100">{step.label}</h2>
                    <p className="mt-0.5 text-xs text-neutral-400">{step.detail}</p>
                  </div>
                </motion.div>
              );
            })}
          </div>
          <div className="mt-6 flex items-start gap-3 rounded-lg border border-white/10 bg-[#141417] p-3.5 text-xs leading-5 text-neutral-400">
            <CircleDotDashed className="mt-0.5 h-4 w-4 shrink-0 text-[#56B4E9]" />
            <p>
              Elapsed time is measured locally. Stage progress is not simulated; all maps, cell classifications, and uncertainty scores return atomically upon completion.
            </p>
          </div>
        </section>
      </div>
    </motion.div>
  );
}
