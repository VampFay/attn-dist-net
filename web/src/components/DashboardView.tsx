import {AnimatePresence, motion, useReducedMotion} from 'motion/react';
import {
  Activity,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  FileImage,
  FileText,
  Focus,
  Gauge,
  Info,
  Layers3,
  Maximize,
  Minus,
  Plus,
  RotateCcw,
  ScanSearch,
  Settings,
  ShieldAlert,
  Sparkles,
  TableProperties,
  Target,
  X,
} from 'lucide-react';
import {useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type MouseEvent} from 'react';
import type {AnalysisResult, HealthStatus, NucleusMeasurement, ResultView} from '../types';
import {cn} from '../utils';

interface DashboardViewProps {
  result: AnalysisResult;
  sourceUrl: string | null;
  caseId: string;
  fileName: string;
  health: HealthStatus | null;
  onReset: () => void;
}

const OKABE_ITO_CLASSES = [
  {id: 1, key: '1', label: 'Neoplastic', short: 'NEO', hex: '#D55E00'},
  {id: 2, key: '2', label: 'Inflammatory', short: 'INF', hex: '#56B4E9'},
  {id: 3, key: '3', label: 'Connective', short: 'CON', hex: '#009E73'},
  {id: 4, key: '4', label: 'Dead', short: 'DEAD', hex: '#E69F00'},
  {id: 5, key: '5', label: 'Epithelial', short: 'EPI', hex: '#0072B2'},
] as const;

const CLASS_BY_ID: Record<number, (typeof OKABE_ITO_CLASSES)[number]> = Object.fromEntries(
  OKABE_ITO_CLASSES.map((item) => [item.id, item]),
);

const BASE_VIEWS: Array<{id: ResultView; label: string; icon: typeof Eye}> = [
  {id: 'source', label: 'Raw H&E', icon: FileImage},
  {id: 'overlay', label: 'Contours', icon: Eye},
  {id: 'instances', label: 'Instances', icon: Layers3},
  {id: 'foreground_score', label: 'Foreground', icon: ScanSearch},
  {id: 'distance', label: 'Distance', icon: Target},
];

function dataUrl(base64: string): string {
  return `data:image/png;base64,${base64}`;
}

function downloadBase64(base64: string, mime: string, filename: string): void {
  const link = document.createElement('a');
  link.href = `data:${mime};base64,${base64}`;
  link.download = filename;
  link.click();
}

function MetricBars({values, color}: {values: number[]; color: string}) {
  if (values.length === 0) {
    return (
      <div className="absolute inset-x-1 bottom-5 top-1 flex items-center justify-center font-mono text-[9px] text-neutral-500">
        No data
      </div>
    );
  }
  const bins = 16;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min;
  const counts = Array.from({length: bins}, () => 0);
  for (const value of values) {
    const idx = span > 0 ? Math.min(bins - 1, Math.floor(((value - min) / span) * bins)) : 0;
    counts[idx] += 1;
  }
  const peakCount = Math.max(...counts, 1);
  return (
    <div
      className="absolute inset-x-1 bottom-5 top-1 flex items-end gap-px overflow-hidden"
      aria-label={`Distribution histogram across ${values.length} instances`}
    >
      {counts.map((count, index) => (
        <span
          key={index}
          className="min-w-0 flex-1 opacity-85"
          style={{
            height: `${count > 0 ? Math.max(8, (count / peakCount) * 100) : 0}%`,
            backgroundColor: color,
          }}
          title={`${count} nuclei`}
        />
      ))}
    </div>
  );
}

type SortKey = 'instance_id' | 'area_px' | 'confidence' | 'eccentricity';
const PAGE_SIZE = 100;

export function DashboardView({result, sourceUrl, caseId, fileName, health, onReset}: DashboardViewProps) {
  const reduceMotion = useReducedMotion();
  const hasTypeMap = Boolean(result.images.type_map);
  const [activeView, setActiveView] = useState<ResultView>(hasTypeMap ? 'type_map' : 'overlay');
  const [zoom, setZoom] = useState(1);
  const [rotation, setRotation] = useState(0);
  const [overlayOpacity, setOverlayOpacity] = useState(100);
  const [hideOverlay, setHideOverlay] = useState(false);
  const [spacePeek, setSpacePeek] = useState(false);
  const [splitMode, setSplitMode] = useState(false);
  const [splitPct, setSplitPct] = useState(50);
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);
  const [cursorCoords, setCursorCoords] = useState<{x: number; y: number} | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(
    result.xai?.triage_ids?.[0] ?? null,
  );
  const [classFilter, setClassFilter] = useState<number | null>(null);
  const [triageOnly, setTriageOnly] = useState(false);
  const [showMobileSettings, setShowMobileSettings] = useState(false);
  const [sortKey, setSortKey] = useState<SortKey>(result.xai ? 'confidence' : 'instance_id');
  const [sortAsc, setSortAsc] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(0);
  const stageRef = useRef<HTMLDivElement>(null);

  const imgW = result.provenance.input_width || 256;
  const imgH = result.provenance.input_height || 256;

  const views = useMemo(() => {
    const next: Array<{id: ResultView; label: string; icon: typeof Eye}> = [
      BASE_VIEWS[0],
      BASE_VIEWS[1],
    ];
    if (result.images.type_map) {
      next.push({id: 'type_map', label: '5-Class Map', icon: Activity});
    }
    if (result.images.xai_neoplastic) {
      next.push({id: 'xai_neoplastic', label: 'XAI Neoplastic', icon: Sparkles});
    }
    if (result.images.xai_uncertainty) {
      next.push({id: 'xai_uncertainty', label: 'XAI Entropy', icon: ShieldAlert});
    }
    next.push(BASE_VIEWS[2], BASE_VIEWS[3], BASE_VIEWS[4]);
    if (result.images.hv_map) {
      next.push({id: 'hv_map', label: 'HV Field', icon: Layers3});
    }
    if (result.images.tta_disagreement) {
      next.push({id: 'tta_disagreement', label: 'TTA Variance', icon: Gauge});
    }
    return next;
  }, [
    result.images.type_map,
    result.images.xai_neoplastic,
    result.images.xai_uncertainty,
    result.images.hv_map,
    result.images.tta_disagreement,
  ]);

  const encodedView = activeView === 'source' ? null : (result.images[activeView] ?? null);
  const activeLayerUrl = encodedView ? dataUrl(encodedView) : sourceUrl;
  const effectiveOpacity = hideOverlay || spacePeek ? 0 : overlayOpacity / 100;

  const measurementMap = useMemo(() => {
    const map = new Map<number, NucleusMeasurement>();
    for (const row of result.measurements) {
      map.set(row.instance_id, row);
    }
    return map;
  }, [result.measurements]);

  const selectedNucleus = selectedId !== null ? (measurementMap.get(selectedId) ?? null) : null;
  const triageIds = result.xai?.triage_ids ?? [];
  const triageIndex = selectedId !== null ? triageIds.indexOf(selectedId) : -1;

  const stepTriage = useCallback(
    (delta: number) => {
      if (triageIds.length === 0) return;
      const current = selectedId !== null ? triageIds.indexOf(selectedId) : -1;
      const nextIdx =
        current === -1
          ? delta > 0
            ? 0
            : triageIds.length - 1
          : (current + delta + triageIds.length) % triageIds.length;
      setSelectedId(triageIds[nextIdx]);
    },
    [selectedId, triageIds],
  );

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')) {
        return;
      }
      if (event.code === 'Space') {
        event.preventDefault();
        setSpacePeek(true);
        return;
      }
      if (event.key === 'h' || event.key === 'H') {
        setHideOverlay((v) => !v);
      } else if (event.key === 's' || event.key === 'S') {
        if (sourceUrl) setSplitMode((v) => !v);
      } else if (event.key === '0') {
        setZoom(1);
        setRotation(0);
      } else if (event.key === '+' || event.key === '=') {
        setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))));
      } else if (event.key === '-') {
        setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))));
      } else if (event.key === '[') {
        stepTriage(-1);
      } else if (event.key === ']') {
        stepTriage(1);
      } else if (event.key === 'Escape') {
        setSelectedId(null);
      } else {
        const num = Number(event.key);
        if (num >= 1 && num <= views.length) {
          setActiveView(views[num - 1].id);
        }
      }
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code === 'Space') setSpacePeek(false);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [sourceUrl, stepTriage, views]);

  const areas = useMemo(() => result.measurements.map((row) => row.area_px), [result.measurements]);
  const perimeters = useMemo(() => result.measurements.map((row) => row.perimeter_px), [result.measurements]);
  const eccentricities = useMemo(() => result.measurements.map((row) => row.eccentricity), [result.measurements]);

  const filteredMeasurements = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const base = result.measurements.filter((row) => {
      if (classFilter !== null && row.cell_type_id !== classFilter) return false;
      if (triageOnly && row.xai_flag !== 'uncertain' && row.xai_flag !== 'borderline_neoplastic') {
        return false;
      }
      if (!query) return true;
      return (
        String(row.instance_id).includes(query) ||
        (row.cell_type ?? '').toLowerCase().includes(query)
      );
    });
    return [...base].sort((a, b) => {
      const av = sortKey === 'confidence' ? (a.confidence ?? 1) : a[sortKey];
      const bv = sortKey === 'confidence' ? (b.confidence ?? 1) : b[sortKey];
      return sortAsc ? av - bv : bv - av;
    });
  }, [result.measurements, searchQuery, classFilter, triageOnly, sortKey, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(filteredMeasurements.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = filteredMeasurements.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);
  const exportPrefix = caseId.replace(/[^a-z0-9_-]+/gi, '-').toLowerCase() || 'attn-dist';

  function toggleSort(nextKey: SortKey) {
    setPage(0);
    if (sortKey === nextKey) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(nextKey);
      setSortAsc(nextKey === 'instance_id' || nextKey === 'confidence');
    }
  }

  function clientToImageCoords(event: MouseEvent<SVGSVGElement>): {x: number; y: number} | null {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = ((event.clientX - rect.left) / rect.width) * imgW;
    const y = ((event.clientY - rect.top) / rect.height) * imgH;
    return {x: Math.max(0, Math.min(imgW, x)), y: Math.max(0, Math.min(imgH, y))};
  }

  function handleCanvasClick(event: MouseEvent<SVGSVGElement>) {
    if (isDraggingSplit) return;
    const pt = clientToImageCoords(event);
    if (!pt) return;
    let bestId: number | null = null;
    let bestDist = Infinity;
    for (const row of result.measurements) {
      const dx = row.centroid_x - pt.x;
      const dy = row.centroid_y - pt.y;
      const dist = Math.hypot(dx, dy);
      const hitRadius = Math.max(Math.sqrt(row.area_px / Math.PI) + 6, 12);
      if (dist <= hitRadius && dist < bestDist) {
        bestDist = dist;
        bestId = row.instance_id;
      }
    }
    setSelectedId(bestId);
  }

  function handleSplitPointer(clientX: number) {
    if (!stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(5, Math.min(95, pct)));
  }

  const opacityProgressStyle = {'--range-progress': `${overlayOpacity}%`} as CSSProperties;

  return (
    <motion.div
      initial={{opacity: 0}}
      animate={{opacity: 1}}
      transition={{duration: reduceMotion ? 0 : 0.15}}
      className="h-full w-full overflow-y-auto bg-[#0d0d0f] text-neutral-200 xl:overflow-hidden"
    >
      <div className="flex min-h-full flex-col xl:h-full xl:flex-row xl:overflow-hidden">
        <div className="border-b border-white/10 bg-[#141417] p-3 md:hidden">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="min-w-0 truncate font-mono text-[11px] font-bold text-neutral-200">{caseId}</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                aria-expanded={showMobileSettings}
                aria-controls="mobile-analysis-settings"
                onClick={() => setShowMobileSettings((open) => !open)}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-[10px] font-semibold uppercase transition-colors duration-100',
                  showMobileSettings
                    ? 'border-[#56B4E9]/50 bg-[#56B4E9]/15 text-[#56B4E9]'
                    : 'border-white/10 bg-[#1b1b1f] text-neutral-300 hover:text-white',
                )}
              >
                <Settings className="h-3.5 w-3.5" />
                Settings
              </button>
              <button
                type="button"
                onClick={onReset}
                className="rounded border border-white/15 bg-white/[0.06] px-2.5 py-1.5 text-[10px] font-semibold uppercase text-neutral-200 hover:bg-white/10 hover:text-white"
              >
                Close
              </button>
            </div>
          </div>

          <div className="mt-2.5 flex flex-wrap gap-1.5" role="group" aria-label="Analysis view selector">
            {views.map(({id, label, icon: Icon}) => (
              <button
                key={id}
                type="button"
                aria-pressed={activeView === id}
                onClick={() => setActiveView(id)}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-[10px] font-semibold uppercase transition-colors duration-100',
                  activeView === id
                    ? 'border-[#56B4E9]/60 bg-[#56B4E9]/15 text-[#56B4E9]'
                    : 'border-white/10 bg-[#1b1b1f] text-neutral-300 hover:bg-[#232329] hover:text-white',
                )}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}
          </div>

          {showMobileSettings && (
            <div id="mobile-analysis-settings" className="mt-3 rounded-md border border-white/10 bg-black/40 p-3 font-mono text-[10px] text-neutral-300">
              <div className="mb-2 font-sans text-[10px] font-semibold uppercase text-neutral-400">Inference settings</div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 tabular-nums">
                <div className="flex justify-between gap-2"><span>MASK</span><strong className="text-neutral-100">{result.settings.mask_threshold}</strong></div>
                <div className="flex justify-between gap-2"><span>PEAK</span><strong className="text-neutral-100">{result.settings.peak_threshold}</strong></div>
                <div className="flex justify-between gap-2"><span>MIN AREA</span><strong className="text-neutral-100">{result.settings.min_size} px²</strong></div>
                <div className="flex justify-between gap-2"><span>TTA</span><strong className="text-neutral-100">{result.settings.use_tta ? 'ON' : 'OFF'}</strong></div>
              </div>
            </div>
          )}
        </div>

        <aside className="order-3 flex w-full shrink-0 flex-col border-t border-white/10 bg-[#141417] p-4 md:order-none md:border-b md:border-t-0 xl:w-[260px] xl:min-h-[620px] xl:border-b-0 xl:border-r xl:overflow-y-auto">
          <section>
            <h2 className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">Case provenance</h2>
            <dl className="space-y-1.5 rounded-md border border-white/10 bg-[#1b1b1f] p-3 font-mono text-[11px] tabular-nums">
              <div className="flex justify-between gap-3"><dt className="text-neutral-400">CASE</dt><dd className="truncate text-neutral-100">{caseId}</dd></div>
              <div className="flex justify-between gap-3"><dt className="text-neutral-400">FILE</dt><dd className="max-w-32 truncate text-neutral-200" title={fileName}>{fileName}</dd></div>
              <div className="flex justify-between gap-3"><dt className="text-neutral-400">PATCH</dt><dd className="text-neutral-200">{imgW} × {imgH} px</dd></div>
              <div className="flex justify-between gap-3"><dt className="text-neutral-400">ENGINE</dt><dd className="text-neutral-200">{health?.device ?? result.provenance.runtime_device}</dd></div>
              <div className="flex justify-between gap-3"><dt className="text-neutral-400">MODEL</dt><dd className="max-w-32 truncate text-neutral-200" title={result.provenance.checkpoint_name}>{result.provenance.checkpoint_name}</dd></div>
            </dl>
          </section>

          <section className="mt-5">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-[10px] font-semibold uppercase tracking-wider text-neutral-400">Optical & XAI layers</h2>
              <span className="font-mono text-[9px] text-neutral-400">Keys 1–{views.length}</span>
            </div>
            <div className="space-y-1">
              {views.map(({id, label, icon: Icon}, idx) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={activeView === id}
                  onClick={() => { setActiveView(id); setHideOverlay(false); }}
                  className={cn(
                    'flex w-full items-center justify-between rounded border px-2.5 py-2 text-left transition-colors duration-100',
                    activeView === id
                      ? 'border-[#56B4E9]/60 bg-[#56B4E9]/15 text-white'
                      : 'border-white/8 bg-[#1b1b1f] text-neutral-300 hover:bg-[#232329] hover:text-white',
                  )}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className={cn('h-3.5 w-3.5', activeView === id ? 'text-[#56B4E9]' : 'text-neutral-400')} />
                    <span className="text-[11px] font-semibold">{label}</span>
                  </span>
                  <kbd className="rounded border border-white/10 bg-black/40 px-1.5 py-0.5 font-mono text-[9px] text-neutral-400">
                    {idx + 1}
                  </kbd>
                </button>
              ))}
            </div>
          </section>

          <section className="mt-5">
            <h2 className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">Overlay opacity</h2>
            <div className="rounded-md border border-white/10 bg-[#1b1b1f] p-3">
              <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] tabular-nums">
                <span className="text-neutral-300">Blend over H&E</span>
                <span className="text-neutral-100">{hideOverlay || spacePeek ? '0%' : `${overlayOpacity}%`}</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={overlayOpacity}
                disabled={activeView === 'source'}
                onChange={(event) => { setOverlayOpacity(Number(event.target.value)); setHideOverlay(false); }}
                style={opacityProgressStyle}
                aria-label="Overlay opacity"
                className="range-control w-full disabled:opacity-40"
              />
              <div className="mt-2 flex items-center justify-between text-[10px] text-neutral-400">
                <span>Hold <kbd className="rounded border border-white/15 bg-black/50 px-1 font-mono text-[9px] text-neutral-200">Space</kbd> for raw H&E</span>
                <span><kbd className="rounded border border-white/15 bg-black/50 px-1 font-mono text-[9px] text-neutral-200">H</kbd> hide</span>
              </div>
            </div>
          </section>

          {result.qc && (
            <section className="mt-5">
              <h2 className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">Pre-analytic QC gate</h2>
              <div className="rounded-md border border-white/10 bg-[#1b1b1f] p-3 font-mono text-[10px] tabular-nums">
                <div className="flex items-center justify-between">
                  <span className="text-neutral-400">STATUS</span>
                  <span className={result.qc.flags.length ? 'font-bold text-[#E69F00]' : 'font-bold text-[#009E73]'}>
                    {result.qc.flags.length ? `WARN (${result.qc.flags.length})` : 'PASS'}
                  </span>
                </div>
                <div className="mt-2 flex justify-between text-neutral-300">
                  <span className="text-neutral-400">FOCUS VAR</span>
                  <span>{result.qc.laplacian_variance.toFixed(1)}</span>
                </div>
                <div className="mt-1 flex justify-between text-neutral-300">
                  <span className="text-neutral-400">BLANK GLASS</span>
                  <span>{(result.qc.blank_glass_fraction * 100).toFixed(0)}%</span>
                </div>
                <div className="mt-1 flex justify-between text-neutral-300">
                  <span className="text-neutral-400">TISSUE FOLD</span>
                  <span>{(result.qc.tissue_fold_fraction * 100).toFixed(1)}%</span>
                </div>
                {result.qc.flags.length > 0 && (
                  <p className="mt-2 rounded border border-[#E69F00]/30 bg-[#E69F00]/10 p-2 font-sans text-[10px] leading-4 text-[#E69F00]">
                    {result.qc.flags.join(' · ')}
                  </p>
                )}
              </div>
            </section>
          )}

          <section className="mt-5">
            <h2 className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">Inference settings</h2>
            <div className="rounded-md border border-white/10 bg-black/30 p-3 font-mono text-[10px] tabular-nums text-neutral-400">
              <div className="flex justify-between"><span>MASK THRESH</span><strong className="text-neutral-200">{result.settings.mask_threshold}</strong></div>
              <div className="mt-1.5 flex justify-between"><span>PEAK THRESH</span><strong className="text-neutral-200">{result.settings.peak_threshold}</strong></div>
              <div className="mt-1.5 flex justify-between"><span>MIN AREA</span><strong className="text-neutral-200">{result.settings.min_size} px²</strong></div>
              <div className="mt-1.5 flex justify-between"><span>TTA</span><strong className="text-neutral-200">{result.settings.use_tta ? 'ON' : 'OFF'}</strong></div>
            </div>
          </section>

          <button
            className="mt-5 rounded border border-white/15 bg-[#1b1b1f] py-2 text-[11px] font-semibold uppercase text-neutral-300 transition-colors duration-100 hover:bg-[#232329] hover:text-white xl:mt-auto"
            type="button"
            onClick={onReset}
          >
            Close slide
          </button>
        </aside>

        <main className="order-1 relative min-h-[56vh] flex-1 overflow-hidden bg-[#0a0a0c] md:order-none md:min-h-[66vh] xl:min-h-0">
          <div className="absolute left-4 top-4 z-20 flex flex-wrap items-center gap-1 rounded-md border border-white/15 bg-[#141417]/95 p-1 shadow-xl backdrop-blur-sm">
            <span className="flex items-center gap-2 px-2 font-mono text-[11px] font-semibold text-neutral-100">
              <Activity className="h-3.5 w-3.5 text-[#56B4E9]" />
              {spacePeek ? 'Raw H&E (Peek)' : views.find((view) => view.id === activeView)?.label}
            </span>
            <span className="mx-1 h-5 w-px bg-white/10" />
            <button
              className={cn(
                'inline-flex h-7 items-center gap-1.5 rounded px-2 font-mono text-[10px] font-semibold transition-colors duration-100',
                splitMode ? 'bg-[#56B4E9]/20 text-[#56B4E9]' : 'text-neutral-300 hover:bg-white/10 hover:text-white',
              )}
              type="button"
              disabled={!sourceUrl || activeView === 'source'}
              title="Toggle split-curtain H&E swipe (S)"
              onClick={() => setSplitMode((v) => !v)}
            >
              <Columns2 className="h-3.5 w-3.5" />
              Split
            </button>
            <button
              className={cn(
                'inline-flex h-7 items-center gap-1.5 rounded px-2 font-mono text-[10px] font-semibold transition-colors duration-100',
                hideOverlay ? 'bg-[#E69F00]/20 text-[#E69F00]' : 'text-neutral-300 hover:bg-white/10 hover:text-white',
              )}
              type="button"
              disabled={activeView === 'source'}
              title="Hide/show overlay (H)"
              onClick={() => setHideOverlay((v) => !v)}
            >
              {hideOverlay ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              {hideOverlay ? 'Hidden' : 'Visible'}
            </button>
            <span className="mx-1 h-5 w-px bg-white/10" />
            <button
              className="grid h-7 w-7 place-items-center rounded text-neutral-300 hover:bg-white/10 hover:text-white"
              type="button"
              title="Reset view (0)"
              aria-label="Reset view"
              onClick={() => { setZoom(1); setRotation(0); }}
            >
              <Focus className="h-4 w-4" />
            </button>
            <button
              className="grid h-7 w-7 place-items-center rounded text-neutral-300 hover:bg-white/10 hover:text-white"
              type="button"
              title="Rotate 90°"
              aria-label="Rotate image"
              onClick={() => setRotation((value) => (value + 90) % 360)}
            >
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>

          <div className="absolute left-4 top-16 z-20 flex w-9 flex-col rounded-md border border-white/15 bg-[#141417]/95 p-1 shadow-xl">
            <button className="grid h-8 place-items-center text-neutral-300 hover:text-white" type="button" title="Zoom in (+)" aria-label="Zoom in" onClick={() => setZoom((value) => Math.min(4, Number((value + 0.25).toFixed(2))))}><Plus className="h-4 w-4" /></button>
            <button className="grid h-8 place-items-center border-y border-white/10 text-neutral-300 hover:text-white" type="button" title="Zoom out (-)" aria-label="Zoom out" onClick={() => setZoom((value) => Math.max(0.5, Number((value - 0.25).toFixed(2))))}><Minus className="h-4 w-4" /></button>
            <button className="grid h-8 place-items-center text-neutral-300 hover:text-white" type="button" title="Fit image (0)" aria-label="Fit image" onClick={() => setZoom(1)}><Maximize className="h-4 w-4" /></button>
          </div>

          <div
            className="absolute inset-0 flex items-center justify-center overflow-hidden bg-[#0a0a0c]"
            onMouseMove={(event) => {
              if (isDraggingSplit) handleSplitPointer(event.clientX);
            }}
            onMouseUp={() => setIsDraggingSplit(false)}
            onMouseLeave={() => {
              setIsDraggingSplit(false);
              setCursorCoords(null);
            }}
          >
            {activeLayerUrl ? (
              <div
                ref={stageRef}
                className="relative h-[76%] max-h-[86%] max-w-[88%] select-none transition-transform duration-150"
                style={{
                  aspectRatio: `${imgW} / ${imgH}`,
                  transform: `scale(${zoom}) rotate(${rotation}deg)`,
                }}
              >
                {sourceUrl && (
                  <img
                    className="block h-full w-full object-contain"
                    src={sourceUrl}
                    alt="Raw H&E specimen"
                    draggable={false}
                  />
                )}

                <AnimatePresence mode="sync">
                  <motion.img
                    key={activeView}
                    initial={reduceMotion ? false : {opacity: 0}}
                    animate={{opacity: activeView === 'source' ? 1 : effectiveOpacity}}
                    exit={{opacity: 0}}
                    transition={{duration: reduceMotion ? 0 : 0.14}}
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                    style={
                      splitMode && sourceUrl && activeView !== 'source'
                        ? {clipPath: `inset(0 ${100 - splitPct}% 0 0)`}
                        : undefined
                    }
                    src={activeLayerUrl}
                    alt={`${activeView} analysis view`}
                    draggable={false}
                  />
                </AnimatePresence>

                <svg
                  viewBox={`0 0 ${imgW} ${imgH}`}
                  className="absolute inset-0 h-full w-full cursor-crosshair"
                  onMouseMove={(event) => setCursorCoords(clientToImageCoords(event))}
                  onClick={handleCanvasClick}
                  role="img"
                  aria-label="Interactive nucleus hit layer. Click any nucleus to inspect its 5-class probabilities and morphometrics."
                >
                  {selectedNucleus && (
                    <g pointerEvents="none">
                      <circle
                        cx={selectedNucleus.centroid_x}
                        cy={selectedNucleus.centroid_y}
                        r={Math.max(Math.sqrt(selectedNucleus.area_px / Math.PI) + 4, 8)}
                        fill="none"
                        stroke="#ffffff"
                        strokeWidth={Math.max(1.5, imgW / 180)}
                      />
                      <circle
                        cx={selectedNucleus.centroid_x}
                        cy={selectedNucleus.centroid_y}
                        r={Math.max(Math.sqrt(selectedNucleus.area_px / Math.PI) + 6, 10)}
                        fill="none"
                        stroke={
                          selectedNucleus.cell_type_id
                            ? (CLASS_BY_ID[selectedNucleus.cell_type_id]?.hex ?? '#56B4E9')
                            : '#56B4E9'
                        }
                        strokeWidth={Math.max(1.2, imgW / 220)}
                        strokeDasharray="4 2"
                      />
                    </g>
                  )}
                </svg>

                {splitMode && sourceUrl && activeView !== 'source' && (
                  <div
                    role="slider"
                    aria-label="Split curtain H&E comparison divider"
                    aria-valuemin={5}
                    aria-valuemax={95}
                    aria-valuenow={Math.round(splitPct)}
                    tabIndex={0}
                    onMouseDown={(event) => {
                      event.stopPropagation();
                      setIsDraggingSplit(true);
                    }}
                    onKeyDown={(event) => {
                      if (event.key === 'ArrowLeft') setSplitPct((p) => Math.max(5, p - 5));
                      if (event.key === 'ArrowRight') setSplitPct((p) => Math.min(95, p + 5));
                    }}
                    className="absolute inset-y-0 z-30 w-0.5 cursor-ew-resize bg-white shadow-[0_0_8px_rgba(0,0,0,0.9)]"
                    style={{left: `${splitPct}%`}}
                  >
                    <div className="absolute left-1/2 top-1/2 grid h-7 w-7 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border border-white/60 bg-[#141417] text-white shadow-lg">
                      <Columns2 className="h-3.5 w-3.5" />
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="flex flex-col items-center gap-2 text-neutral-400">
                <FileImage className="h-8 w-8" />
                <span className="font-mono text-[11px] uppercase">Source preview unavailable in this browser</span>
              </div>
            )}
          </div>

          <AnimatePresence>
            {selectedNucleus && (
              <motion.div
                initial={reduceMotion ? false : {opacity: 0, y: 8}}
                animate={{opacity: 1, y: 0}}
                exit={reduceMotion ? {opacity: 0} : {opacity: 0, y: 6}}
                transition={{duration: 0.16}}
                className="absolute bottom-14 left-4 z-30 w-72 rounded-lg border border-white/15 bg-[#141417]/95 p-3.5 shadow-2xl backdrop-blur-sm"
              >
                <div className="flex items-start justify-between gap-2 border-b border-white/10 pb-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <Crosshair className="h-3.5 w-3.5 text-[#56B4E9]" />
                      <span className="font-mono text-xs font-bold text-white tabular-nums">
                        Nucleus #{selectedNucleus.instance_id}
                      </span>
                      {selectedNucleus.cell_type && (
                        <span
                          className="rounded px-1.5 py-0.5 font-mono text-[9px] font-bold uppercase text-black"
                          style={{
                            backgroundColor:
                              CLASS_BY_ID[selectedNucleus.cell_type_id ?? 1]?.hex ?? '#56B4E9',
                          }}
                        >
                          {selectedNucleus.cell_type}
                        </span>
                      )}
                    </div>
                    <div className="mt-1 font-mono text-[10px] text-neutral-400 tabular-nums">
                      ({selectedNucleus.centroid_x.toFixed(1)}, {selectedNucleus.centroid_y.toFixed(1)}) · Area {selectedNucleus.area_px} px²
                    </div>
                  </div>
                  <button
                    type="button"
                    aria-label="Close cell inspector"
                    onClick={() => setSelectedId(null)}
                    className="rounded p-1 text-neutral-400 hover:bg-white/10 hover:text-white"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>

                {selectedNucleus.class_probs && (
                  <div className="mt-2.5 space-y-1.5 font-mono text-[10px] tabular-nums">
                    {OKABE_ITO_CLASSES.map((cls, i) => {
                      const p = (selectedNucleus.class_probs?.[i] ?? 0) * 100;
                      return (
                        <div key={cls.id}>
                          <div className="mb-0.5 flex justify-between text-neutral-300">
                            <span>{cls.label}</span>
                            <span>{p.toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded bg-white/10">
                            <div className="h-full rounded" style={{width: `${p}%`, backgroundColor: cls.hex}} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                <div className="mt-3 grid grid-cols-3 gap-1.5 border-t border-white/10 pt-2.5 font-mono text-[10px] tabular-nums">
                  <div className="rounded bg-black/40 p-1.5">
                    <span className="block text-[9px] text-neutral-400">CONF</span>
                    <strong className="text-neutral-100">
                      {selectedNucleus.confidence !== undefined
                        ? `${(selectedNucleus.confidence * 100).toFixed(1)}%`
                        : '—'}
                    </strong>
                  </div>
                  <div className="rounded bg-black/40 p-1.5">
                    <span className="block text-[9px] text-neutral-400">ENTROPY</span>
                    <strong className="text-neutral-100">
                      {selectedNucleus.entropy_norm !== undefined
                        ? selectedNucleus.entropy_norm.toFixed(2)
                        : '—'}
                    </strong>
                  </div>
                  <div className="rounded bg-black/40 p-1.5">
                    <span className="block text-[9px] text-neutral-400">CIRC</span>
                    <strong className="text-neutral-100">
                      {selectedNucleus.circularity !== undefined
                        ? selectedNucleus.circularity.toFixed(2)
                        : '—'}
                    </strong>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          <div className="absolute bottom-4 left-4 z-20 flex flex-wrap items-center gap-3 rounded-md border border-white/15 bg-[#141417]/95 px-3 py-1.5 font-mono text-[10px] font-semibold text-neutral-300 tabular-nums">
            <span>ZOOM {Math.round(zoom * 100)}%</span>
            <span className="h-3 w-px bg-white/15" />
            <span>{imgW} × {imgH} px</span>
            {cursorCoords && (
              <>
                <span className="h-3 w-px bg-white/15" />
                <span>X {Math.round(cursorCoords.x)} · Y {Math.round(cursorCoords.y)}</span>
              </>
            )}
            <span className="hidden h-3 w-px bg-white/15 sm:inline" />
            <span className="hidden text-neutral-400 sm:inline">Click any nucleus to inspect</span>
          </div>
        </main>

        <aside className="order-2 flex w-full shrink-0 flex-col gap-3.5 border-t border-white/10 bg-[#101013] p-4 md:order-none xl:w-[390px] xl:border-l xl:border-t-0 xl:overflow-y-auto">
          {result.xai && (
            <section className="shrink-0 overflow-hidden rounded-lg border border-[#D55E00]/35 bg-[#141417]">
              <header className="flex items-center justify-between border-b border-white/10 bg-[#D55E00]/10 px-3 py-2">
                <h2 className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wide text-neutral-100">
                  <Sparkles className="h-3.5 w-3.5 text-[#D55E00]" />
                  Neoplastic burden & XAI
                </h2>
                <span className="rounded bg-black/50 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-neutral-300">
                  RUO · Non-diagnostic
                </span>
              </header>
              <div className="p-3.5">
                <div className="flex items-end justify-between gap-3">
                  <div>
                    <span className="text-[10px] font-semibold uppercase text-neutral-400">
                      Neoplastic-class nuclei
                    </span>
                    <div className="mt-1 flex items-baseline gap-2 tabular-nums">
                      <strong className="font-mono text-3xl font-bold text-white">
                        {result.xai.neoplastic_count.toLocaleString()}
                      </strong>
                      <span className="font-mono text-xs text-neutral-400">
                        / {result.metrics.nucleus_count.toLocaleString()} total
                      </span>
                    </div>
                  </div>
                  <div className="text-right font-mono tabular-nums">
                    <span className="block text-[10px] uppercase text-neutral-400">Mean confidence</span>
                    <strong className="mt-0.5 block text-lg font-bold text-[#56B4E9]">
                      {(result.xai.mean_confidence * 100).toFixed(1)}%
                    </strong>
                  </div>
                </div>

                <dl className="mt-3 grid grid-cols-2 gap-2 font-mono text-[10px] tabular-nums">
                  <div className="rounded border border-white/10 bg-black/30 p-2">
                    <dt className="text-[9px] uppercase text-neutral-400">Count fraction</dt>
                    <dd className="mt-0.5 text-sm font-bold text-neutral-100">{result.xai.neoplastic_count_pct.toFixed(1)}%</dd>
                  </div>
                  <div className="rounded border border-white/10 bg-black/30 p-2">
                    <dt className="text-[9px] uppercase text-neutral-400">Area fraction</dt>
                    <dd className="mt-0.5 text-sm font-bold text-neutral-100">{result.xai.neoplastic_area_pct.toFixed(1)}%</dd>
                  </div>
                  <div className="rounded border border-white/10 bg-black/30 p-2">
                    <dt className="text-[9px] uppercase text-neutral-400">Neo / Infl ratio</dt>
                    <dd className="mt-0.5 text-xs font-semibold text-neutral-200">{result.xai.neoplastic_to_inflammatory_ratio.toFixed(2)}×</dd>
                  </div>
                  <div className="rounded border border-white/10 bg-black/30 p-2">
                    <dt className="text-[9px] uppercase text-neutral-400">Pleomorphism CV</dt>
                    <dd className="mt-0.5 text-xs font-semibold text-neutral-200">{result.xai.pleomorphism_area_cv.toFixed(3)}</dd>
                  </div>
                </dl>

                <div className="mt-3 flex items-center justify-between gap-2 rounded border border-white/10 bg-[#1b1b1f] p-2.5">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase text-neutral-200">
                      <AlertTriangle className="h-3.5 w-3.5 text-[#E69F00]" />
                      Review queue ({triageIds.length})
                    </div>
                    <p className="mt-0.5 font-mono text-[9px] text-neutral-400 tabular-nums">
                      {result.xai.flagged_uncertain_count} uncertain · {result.xai.flagged_borderline_neoplastic_count} borderline neo
                    </p>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      disabled={triageIds.length === 0}
                      onClick={() => stepTriage(-1)}
                      title="Previous uncertain nucleus ([)"
                      aria-label="Previous uncertain nucleus"
                      className="grid h-7 w-7 place-items-center rounded border border-white/15 bg-black/40 text-neutral-200 hover:bg-white/10 disabled:opacity-35"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                    </button>
                    <span className="min-w-10 text-center font-mono text-[10px] text-neutral-300 tabular-nums">
                      {triageIndex >= 0 ? `${triageIndex + 1}/${triageIds.length}` : `0/${triageIds.length}`}
                    </span>
                    <button
                      type="button"
                      disabled={triageIds.length === 0}
                      onClick={() => stepTriage(1)}
                      title="Next uncertain nucleus (])"
                      aria-label="Next uncertain nucleus"
                      className="grid h-7 w-7 place-items-center rounded border border-white/15 bg-black/40 text-neutral-200 hover:bg-white/10 disabled:opacity-35"
                    >
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                <div className="mt-3 rounded border border-white/10 bg-black/30 p-2.5 text-[10px] leading-4 text-neutral-400">
                  <div className="mb-1 flex items-center gap-1.5 font-semibold uppercase text-neutral-300">
                    <Info className="h-3 w-3 text-[#56B4E9]" />
                    Model benchmark reference (not slide accuracy)
                  </div>
                  <div className="font-mono text-[10px] text-neutral-300 tabular-nums">
                    PanNuke Fold-3 (n={result.xai.benchmark_reference.n_patches.toLocaleString()}): bPQ {result.xai.benchmark_reference.bpq} · mPQ {result.xai.benchmark_reference.mpq} · Neo PQ {result.xai.benchmark_reference.neoplastic_pq} · F1 {result.xai.benchmark_reference.detection_f1}
                  </div>
                  <p className="mt-1 text-[10px] text-neutral-400">
                    Per-slide accuracy requires ground-truth annotations. Use calibrated confidence and the review queue to audit uncertain nuclei.
                  </p>
                </div>
              </div>
            </section>
          )}

          {result.hover?.type_counts && (
            <section className="shrink-0 overflow-hidden rounded-lg border border-white/10 bg-[#141417]">
              <header className="flex items-center justify-between border-b border-white/10 px-3 py-2">
                <h2 className="text-[11px] font-semibold uppercase tracking-wide text-neutral-300">
                  5-Class breakdown (Okabe-Ito)
                </h2>
                {classFilter !== null && (
                  <button
                    type="button"
                    onClick={() => { setClassFilter(null); setPage(0); }}
                    className="font-mono text-[10px] text-[#56B4E9] hover:underline"
                  >
                    Clear filter
                  </button>
                )}
              </header>
              <div className="space-y-1.5 p-3 font-mono text-[11px] tabular-nums">
                {OKABE_ITO_CLASSES.map((cls) => {
                  const count = result.hover?.type_counts?.[cls.key] ?? 0;
                  const pct = result.metrics.nucleus_count > 0 ? (count / result.metrics.nucleus_count) * 100 : 0;
                  const active = classFilter === cls.id;
                  return (
                    <button
                      key={cls.id}
                      type="button"
                      onClick={() => { setClassFilter(active ? null : cls.id); setPage(0); }}
                      className={cn(
                        'block w-full rounded border p-1.5 text-left transition-colors duration-100',
                        active ? 'border-white/40 bg-white/10' : 'border-transparent hover:bg-white/[0.04]',
                      )}
                    >
                      <div className="mb-1 flex items-center justify-between text-neutral-200">
                        <span className="flex items-center gap-2">
                          <span className="h-2.5 w-2.5 rounded-sm" style={{backgroundColor: cls.hex}} />
                          <span>{cls.label}</span>
                        </span>
                        <span className="text-neutral-300">{count} ({pct.toFixed(1)}%)</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded bg-white/10">
                        <div className="h-full rounded" style={{width: `${Math.min(100, pct)}%`, backgroundColor: cls.hex}} />
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          )}

          <section className="shrink-0 overflow-hidden rounded-lg border border-white/10 bg-[#141417]">
            <header className="flex items-center justify-between border-b border-white/10 px-3 py-2">
              <h2 className="text-[11px] font-semibold uppercase tracking-wide text-neutral-300">Morphometry histograms</h2>
              <span className="font-mono text-[10px] text-neutral-400 tabular-nums">
                Mean area {result.metrics.mean_area_px.toFixed(1)} px²
              </span>
            </header>
            <div className="p-3">
              <div className="grid h-24 grid-cols-3 gap-2">
                <div className="relative border-b border-l border-white/15"><MetricBars values={areas} color="#56B4E9" /><span className="absolute inset-x-0 bottom-0.5 text-center font-mono text-[9px] uppercase text-neutral-400">Area</span></div>
                <div className="relative border-b border-l border-white/15"><MetricBars values={perimeters} color="#009E73" /><span className="absolute inset-x-0 bottom-0.5 text-center font-mono text-[9px] uppercase text-neutral-400">Perim</span></div>
                <div className="relative border-b border-l border-white/15"><MetricBars values={eccentricities} color="#E69F00" /><span className="absolute inset-x-0 bottom-0.5 text-center font-mono text-[9px] uppercase text-neutral-400">Eccent</span></div>
              </div>
            </div>
          </section>

          <section className="shrink-0 overflow-hidden rounded-lg border border-white/10 bg-[#141417]">
            <header className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-3 py-2">
              <h2 className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-neutral-300">
                <TableProperties className="h-3.5 w-3.5 text-neutral-400" />
                Nuclei ({filteredMeasurements.length})
              </h2>
              <div className="flex items-center gap-1.5">
                {result.xai && (
                  <button
                    type="button"
                    aria-pressed={triageOnly}
                    onClick={() => { setTriageOnly((v) => !v); setPage(0); }}
                    className={cn(
                      'rounded border px-2 py-0.5 font-mono text-[9px] font-semibold uppercase transition-colors duration-100',
                      triageOnly
                        ? 'border-[#E69F00]/60 bg-[#E69F00]/15 text-[#E69F00]'
                        : 'border-white/10 bg-[#1b1b1f] text-neutral-300 hover:text-white',
                    )}
                  >
                    Flagged
                  </button>
                )}
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(event) => { setSearchQuery(event.target.value); setPage(0); }}
                  placeholder="ID / class"
                  aria-label="Filter instances by ID or class"
                  className="w-24 rounded border border-white/15 bg-[#0d0d0f] px-2 py-0.5 font-mono text-[10px] text-neutral-200 placeholder:text-neutral-500"
                />
              </div>
            </header>
            <div className="max-h-52 overflow-auto">
              <table className="w-full border-collapse font-mono text-[10px] tabular-nums">
                <thead className="sticky top-0 bg-[#1b1b1f] text-neutral-300">
                  <tr>
                    <th scope="col" className="px-2.5 py-2 text-left"><button type="button" onClick={() => toggleSort('instance_id')} className="hover:text-white">ID</button></th>
                    {result.xai && <th scope="col" className="px-2 py-2 text-left">TYPE</th>}
                    {result.xai && <th scope="col" className="px-2 py-2 text-right"><button type="button" onClick={() => toggleSort('confidence')} className="hover:text-white">CONF</button></th>}
                    <th scope="col" className="px-2 py-2 text-right"><button type="button" onClick={() => toggleSort('area_px')} className="hover:text-white">AREA</button></th>
                    <th scope="col" className="px-2.5 py-2 text-right"><button type="button" onClick={() => toggleSort('eccentricity')} className="hover:text-white">ECC</button></th>
                  </tr>
                </thead>
                <tbody>
                  {pageRows.map((row) => {
                    const isSelected = selectedId === row.instance_id;
                    const cls = row.cell_type_id ? CLASS_BY_ID[row.cell_type_id] : undefined;
                    return (
                      <tr
                        key={row.instance_id}
                        onClick={() => setSelectedId(row.instance_id)}
                        className={cn(
                          'cursor-pointer border-t border-white/5 transition-colors duration-100',
                          isSelected
                            ? 'bg-[#56B4E9]/20 text-white'
                            : 'text-neutral-300 hover:bg-white/[0.04]',
                        )}
                      >
                        <td className="px-2.5 py-1.5 font-semibold">{row.instance_id}</td>
                        {result.xai && (
                          <td className="px-2 py-1.5">
                            <span className="inline-flex items-center gap-1.5">
                              {cls && <span className="h-2 w-2 rounded-sm" style={{backgroundColor: cls.hex}} />}
                              <span>{cls?.short ?? '—'}</span>
                            </span>
                          </td>
                        )}
                        {result.xai && (
                          <td className={cn(
                            'px-2 py-1.5 text-right',
                            row.xai_flag === 'uncertain' ? 'font-bold text-[#E69F00]' : 'text-neutral-200',
                          )}>
                            {row.confidence !== undefined ? `${(row.confidence * 100).toFixed(0)}%` : '—'}
                          </td>
                        )}
                        <td className="px-2 py-1.5 text-right">{row.area_px}</td>
                        <td className="px-2.5 py-1.5 text-right">{row.eccentricity.toFixed(2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {filteredMeasurements.length === 0 && (
                <p className="p-5 text-center text-[11px] text-neutral-400">
                  No nuclei match the active filter.
                </p>
              )}
            </div>
            {filteredMeasurements.length > PAGE_SIZE && (
              <div className="flex items-center justify-between border-t border-white/10 px-3 py-1.5 font-mono text-[10px] text-neutral-300 tabular-nums">
                <span>Page {safePage + 1}/{totalPages}</span>
                <div className="flex gap-1.5">
                  <button type="button" disabled={safePage === 0} onClick={() => setPage((p) => Math.max(0, p - 1))} className="rounded border border-white/15 px-2 py-0.5 disabled:opacity-40">Prev</button>
                  <button type="button" disabled={safePage + 1 >= totalPages} onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))} className="rounded border border-white/15 px-2 py-0.5 disabled:opacity-40">Next</button>
                </div>
              </div>
            )}
          </section>

          <section className="mb-4 shrink-0 overflow-hidden rounded-lg border border-white/10 bg-[#141417]">
            <header className="border-b border-white/10 px-3 py-2">
              <h2 className="text-[11px] font-semibold uppercase tracking-wide text-neutral-300">Clinical & research exports</h2>
            </header>
            <div className="grid grid-cols-2 gap-2 p-3 sm:grid-cols-4">
              <button className="flex items-center justify-center gap-1.5 rounded border border-white/15 bg-[#1b1b1f] px-2 py-2 text-[10px] font-semibold uppercase text-neutral-200 hover:bg-[#232329]" type="button" onClick={() => downloadBase64(result.downloads.csv, 'text/csv', `${exportPrefix}-measurements.csv`)}><Download className="h-3.5 w-3.5" />CSV</button>
              {result.downloads.geojson && <button className="flex items-center justify-center gap-1.5 rounded border border-white/15 bg-[#1b1b1f] px-2 py-2 text-[10px] font-semibold uppercase text-neutral-200 hover:bg-[#232329]" type="button" onClick={() => downloadBase64(result.downloads.geojson!, 'application/geo+json', `${exportPrefix}-nuclei.geojson`)}><Download className="h-3.5 w-3.5" />GeoJSON</button>}
              <button className="flex items-center justify-center gap-1.5 rounded border border-[#56B4E9]/50 bg-[#56B4E9]/15 px-2 py-2 text-[10px] font-semibold uppercase text-white hover:bg-[#56B4E9]/25" type="button" onClick={() => downloadBase64(result.downloads.pdf, 'application/pdf', `${exportPrefix}-report.pdf`)}><FileText className="h-3.5 w-3.5" />PDF</button>
              <button className="flex items-center justify-center gap-1.5 rounded border border-white/15 bg-[#1b1b1f] px-2 py-2 text-[10px] font-semibold uppercase text-neutral-200 hover:bg-[#232329]" type="button" onClick={() => downloadBase64(result.downloads.provenance_json, 'application/json', `${exportPrefix}-provenance.json`)}><Download className="h-3.5 w-3.5" />Proof</button>
            </div>
          </section>
        </aside>
      </div>
    </motion.div>
  );
}
