import {
  Activity,
  BookOpen,
  Cpu,
  FilePlus2,
  Github,
  ShieldCheck,
} from 'lucide-react';
import type {AppState, HealthStatus} from '../types';

interface AppHeaderProps {
  appState: AppState;
  health: HealthStatus | null;
  onNewCase: () => void;
}

export function AppHeader({appState, health, onNewCase}: AppHeaderProps) {
  return (
    <header className="z-50 flex min-h-12 w-full shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-white/10 bg-[#121317] px-4 py-2">
      <div className="flex min-w-0 flex-wrap items-center gap-x-5 gap-y-2 md:gap-x-6">
        <div className="flex items-center gap-2 text-white">
          <Activity className="h-5 w-5 text-blue-500" />
          <span className="text-sm font-bold">ATTN<span className="text-zinc-400">DIST</span></span>
        </div>
        <nav className="flex flex-wrap items-center gap-x-4 gap-y-1.5 md:gap-x-5" aria-label="Project resources">
          <a className="inline-flex items-center text-[10px] font-bold uppercase text-zinc-400 hover:text-white" href="https://github.com/VampFay/attn-dist-net" target="_blank" rel="noopener noreferrer"><Github className="mr-1.5 inline h-3.5 w-3.5" />Project</a>
          <a className="inline-flex items-center text-[10px] font-bold uppercase text-zinc-400 hover:text-white" href="https://github.com/VampFay/attn-dist-net/blob/main/docs/METHODOLOGY.md" target="_blank" rel="noopener noreferrer"><BookOpen className="mr-1.5 inline h-3.5 w-3.5" />Methodology</a>
          {appState === 'results' && (
            <button
              className="inline-flex items-center rounded border border-white/15 bg-white/5 px-2 py-1 text-[10px] font-bold uppercase text-zinc-200 hover:bg-white/10 hover:text-white md:border-0 md:bg-transparent md:px-0 md:py-0 md:text-zinc-400"
              type="button"
              onClick={onNewCase}
            >
              <FilePlus2 className="mr-1.5 inline h-3.5 w-3.5" />
              New analysis
            </button>
          )}
        </nav>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2 border-r border-white/10 pr-3">
          <span className={`h-2 w-2 rounded-full ${health ? health.ready ? 'bg-emerald-400' : health.status === 'invalid_checkpoint' ? 'bg-red-400' : 'bg-amber-400' : 'status-pulse bg-zinc-500'}`} />
          <span className="text-[10px] font-bold uppercase text-zinc-400">{health ? health.ready ? 'Checkpoint verified' : health.status === 'invalid_checkpoint' ? 'Invalid checkpoint' : health.status === 'configuration_error' ? 'Configuration error' : 'Setup required' : 'Checking runtime'}</span>
        </div>
        <div className="flex items-center gap-2 text-zinc-300">
          {health?.device ? <Cpu className="h-4 w-4 text-blue-400" /> : <ShieldCheck className="h-4 w-4 text-zinc-500" />}
          <span className="text-[10px] font-bold uppercase">{health?.operating_mode === 'controlled' ? 'Controlled workspace' : 'Research workspace'}</span>
        </div>
      </div>
    </header>
  );
}
