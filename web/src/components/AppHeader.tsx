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
    <header className="z-50 flex min-h-12 w-full shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-white/10 bg-[#141417] px-4 py-2">
      <div className="flex min-w-0 flex-wrap items-center gap-x-5 gap-y-2 md:gap-x-6">
        <div className="flex items-center gap-2 text-neutral-100">
          <Activity className="h-4 w-4 text-[#56B4E9]" />
          <span className="text-sm font-bold tracking-tight">
            ATTN<span className="text-neutral-400">DIST</span>
          </span>
          <span className="hidden rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-neutral-300 sm:inline">
            RUO · PanNuke 5-Class
          </span>
        </div>
        <nav className="flex flex-wrap items-center gap-x-4 gap-y-1.5 md:gap-x-5" aria-label="Project resources">
          <a
            className="inline-flex items-center text-[11px] font-semibold uppercase text-neutral-400 transition-colors duration-100 hover:text-white"
            href="https://github.com/VampFay/attn-dist-net"
            target="_blank"
            rel="noopener noreferrer"
          >
            <Github className="mr-1.5 inline h-3.5 w-3.5" />
            Project
          </a>
          <a
            className="inline-flex items-center text-[11px] font-semibold uppercase text-neutral-400 transition-colors duration-100 hover:text-white"
            href="https://github.com/VampFay/attn-dist-net/blob/main/docs/METHODOLOGY.md"
            target="_blank"
            rel="noopener noreferrer"
          >
            <BookOpen className="mr-1.5 inline h-3.5 w-3.5" />
            Methodology
          </a>
          {appState === 'results' && (
            <button
              className="inline-flex items-center rounded border border-white/15 bg-white/[0.06] px-2.5 py-1 text-[11px] font-semibold uppercase text-neutral-200 transition-colors duration-100 hover:bg-white/10 hover:text-white"
              type="button"
              onClick={onNewCase}
            >
              <FilePlus2 className="mr-1.5 inline h-3.5 w-3.5" />
              New slide
            </button>
          )}
        </nav>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2 border-r border-white/10 pr-3">
          <span
            className={`h-2 w-2 rounded-full ${
              health
                ? health.ready
                  ? 'bg-[#009E73]'
                  : health.status === 'invalid_checkpoint'
                    ? 'bg-[#D55E00]'
                    : 'bg-[#E69F00]'
                : 'status-pulse bg-neutral-500'
            }`}
          />
          <span className="font-mono text-[10px] font-semibold uppercase text-neutral-300">
            {health
              ? health.ready
                ? (health.checkpoint ?? 'Checkpoint verified')
                : health.status === 'invalid_checkpoint'
                  ? 'Invalid checkpoint'
                  : health.status === 'configuration_error'
                    ? 'Configuration error'
                    : 'Setup required'
              : 'Checking runtime'}
          </span>
        </div>
        <div className="flex items-center gap-2 text-neutral-300">
          {health?.device ? (
            <Cpu className="h-4 w-4 text-[#56B4E9]" />
          ) : (
            <ShieldCheck className="h-4 w-4 text-neutral-400" />
          )}
          <span className="font-mono text-[10px] font-semibold uppercase">
            {health?.device ? `${health.device} · ` : ''}
            {health?.operating_mode === 'controlled' ? 'Controlled' : 'Research Use Only'}
          </span>
        </div>
      </div>
    </header>
  );
}
