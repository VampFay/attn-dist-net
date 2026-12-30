import {motion} from 'motion/react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Cpu,
  Database,
  FileImage,
  FolderOpen,
  Gauge,
  RefreshCw,
  Settings,
  ShieldCheck,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import {useEffect, useRef, useState, type CSSProperties} from 'react';
import {ACTOR_ID_PATTERN, ANALYSIS_ID_PATTERN} from '../api';
import {renderSafeImagePreview} from '../preview';
import type {AnalysisOptions, AnalysisRequest, HealthStatus} from '../types';
import {cn} from '../utils';

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const SUPPORTED_IMAGE_TYPES = new Set(['image/jpeg', 'image/png', 'image/tiff']);
const DEFAULT_OPTIONS: AnalysisOptions = {
  useTta: false,
  maskThreshold: 0.5,
  peakThreshold: 0.35,
  minSize: 10,
};

function createAnalysisId(): string {
  const timestamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d{3}Z$/, 'Z');
  return `ANALYSIS-${timestamp}`;
}

interface UploadViewProps {
  health: HealthStatus | null;
  healthError: string | null;
  analysisError: string | null;
  onAnalyze: (request: AnalysisRequest) => void;
  onRefreshHealth: () => void;
}

function RangeControl({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  const progress = ((value - min) / (max - min)) * 100;
  const style = {'--range-progress': `${progress}%`} as CSSProperties;

  return (
    <label className="block border-b border-white/5 py-3">
      <span className="mb-2 flex items-center justify-between gap-3 text-[11px] font-semibold text-zinc-400">
        {label}<output className="min-w-12 rounded border border-white/10 bg-black/30 px-2 py-1 text-center font-mono text-[10px] text-zinc-200">{value}</output>
      </span>
      <input className="range-control w-full" style={style} aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}

export function UploadView({health, healthError, analysisError, onAnalyze, onRefreshHealth}: UploadViewProps) {
  const [caseId, setCaseId] = useState(createAnalysisId);
  const [bearerToken, setBearerToken] = useState('');
  const [showBearerToken, setShowBearerToken] = useState(false);
  const [actorId, setActorId] = useState('');
  const [touched, setTouched] = useState({token: false, actorId: false});
  const [options, setOptions] = useState(DEFAULT_OPTIONS);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const appliedPostprocessing = useRef<string | null>(null);

  const isControlled = health?.operating_mode === 'controlled';
  const trimmedCaseId = caseId.trim();
  const caseIdError = trimmedCaseId.length === 0
    ? 'Analysis ID is required.'
    : !ANALYSIS_ID_PATTERN.test(trimmedCaseId)
      ? 'Start with a letter or digit; only letters, digits, ., _, :, and - are allowed (1–64 chars).'
      : null;

  const trimmedToken = bearerToken.trim();
  const hasBearerPrefix = /^bearer\s+/i.test(trimmedToken);
  const tokenError = isControlled && trimmedToken.length === 0
    ? 'Bearer token is required in controlled mode.'
    : null;

  const trimmedActorId = actorId.trim();
  const actorIdError = !isControlled
    ? null
    : trimmedActorId.length === 0
      ? 'Actor ID is required in controlled mode.'
      : !ACTOR_ID_PATTERN.test(trimmedActorId)
        ? 'Start with a letter or digit; only letters, digits, ., _, @, :, and - are allowed (1–128 chars).'
        : null;

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    let cancelled = false;
    setPreviewUrl(null);
    void renderSafeImagePreview(file).then((url) => {
      if (!cancelled) setPreviewUrl(url);
    });
    return () => {
      cancelled = true;
    };
  }, [file]);

  useEffect(() => {
    if (!health?.ready || !health.postprocessing) return;
    const key = `${health.checkpoint ?? ''}:${JSON.stringify(health.postprocessing)}`;
    if (appliedPostprocessing.current === key) return;
    const postprocess = health.postprocessing;
    setOptions((current) => ({
      ...current,
      maskThreshold: postprocess.mask_threshold,
      peakThreshold: postprocess.peak_threshold,
      minSize: postprocess.min_size,
    }));
    appliedPostprocessing.current = key;
  }, [health]);

  const selectFile = (candidate: File | undefined) => {
    if (!candidate) return;
    if (!SUPPORTED_IMAGE_TYPES.has(candidate.type)) {
      setFileError('Select a PNG, JPEG, or TIFF image.');
      return;
    }
    if (candidate.size === 0) {
      setFileError('The selected image file is empty.');
      return;
    }
    if (candidate.size > MAX_UPLOAD_BYTES) {
      setFileError('The selected image exceeds the 25 MB limit.');
      return;
    }
    setFile(candidate);
    setFileError(null);
  };

  const canAnalyze = Boolean(
    file
    && health?.ready
    && !caseIdError
    && (!isControlled || (!tokenError && !actorIdError)),
  );
  const validationMessages = [
    caseIdError,
    isControlled ? tokenError : null,
    isControlled ? actorIdError : null,
  ].filter((message): message is string => Boolean(message));

  return (
    <motion.div
      initial={{opacity: 0, y: 8}}
      animate={{opacity: 1, y: 0}}
      exit={{opacity: 0}}
      className="absolute inset-0 flex flex-col gap-5 overflow-y-auto bg-[#0d0d0f] p-4 lg:flex-row lg:overflow-hidden lg:p-6"
    >
      <aside className="flex min-w-0 shrink-0 flex-col rounded-lg border border-white/8 bg-[#141417] p-5 shadow-2xl lg:w-[340px] lg:overflow-y-auto">
        <div className="mb-6 flex items-center justify-between">
          <div><h1 className="text-xl font-bold text-white">Configuration</h1><p className="mt-1 text-xs text-zinc-500">Analysis parameters</p></div>
          <div className="grid h-10 w-10 place-items-center rounded-full border border-white/10 bg-white/5"><Settings className="h-5 w-5 text-zinc-400" /></div>
        </div>

        <section>
          <div className="mb-4 flex items-center gap-2"><Database className="h-4 w-4 text-blue-400" /><h2 className="text-sm font-bold text-zinc-300">{isControlled ? 'Controlled context' : 'Research context'}</h2></div>
          <label className="block text-[10px] font-bold uppercase text-zinc-500">
            Analysis ID
            <input
              className={cn(
                'mt-2 min-w-0 w-full rounded-md border bg-black/40 px-4 py-3 font-mono text-sm text-zinc-200 focus:border-blue-500/60',
                caseIdError ? 'border-red-500/60' : 'border-white/10',
              )}
              value={caseId}
              maxLength={64}
              spellCheck={false}
              aria-invalid={Boolean(caseIdError)}
              aria-describedby={caseIdError ? 'analysis-id-error analysis-id-hint' : 'analysis-id-hint'}
              onChange={(event) => setCaseId(event.target.value)}
            />
          </label>
          <p id="analysis-id-hint" className="mt-1.5 text-[10px] leading-4 text-zinc-500">1–64 chars: start with A–Z, a–z, or 0–9; then letters, digits, ., _, :, or -.</p>
          {caseIdError && <p id="analysis-id-error" role="alert" className="mt-1 text-[10px] leading-4 text-red-300">{caseIdError}</p>}

          {isControlled && (
            <div className="mt-4 space-y-4 rounded-md border border-emerald-500/20 bg-emerald-500/5 p-3">
              <div className="flex items-center gap-2 text-xs font-bold text-emerald-200">
                <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>Controlled authentication</span>
              </div>

              <div>
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor="controlled-bearer-token" className="text-[10px] font-bold uppercase text-zinc-400">
                    Bearer Token <span className="text-amber-300">*</span>
                  </label>
                  <button
                    type="button"
                    className="text-[10px] font-bold uppercase text-blue-400 hover:text-blue-300"
                    aria-pressed={showBearerToken}
                    onClick={() => setShowBearerToken((visible) => !visible)}
                  >
                    {showBearerToken ? 'Hide' : 'Show'}
                  </button>
                </div>
                <input
                  id="controlled-bearer-token"
                  type={showBearerToken ? 'text' : 'password'}
                  autoComplete="off"
                  spellCheck={false}
                  placeholder="Paste API service token"
                  value={bearerToken}
                  aria-required="true"
                  aria-invalid={Boolean(touched.token && tokenError)}
                  aria-describedby={touched.token && tokenError ? 'bearer-token-error bearer-token-hint' : 'bearer-token-hint'}
                  className={cn(
                    'mt-1.5 min-w-0 w-full rounded-md border bg-black/40 px-3 py-2.5 font-mono text-xs text-zinc-200 focus:border-blue-500/60',
                    touched.token && tokenError ? 'border-red-500/60' : 'border-white/10',
                  )}
                  onChange={(event) => setBearerToken(event.target.value)}
                  onBlur={() => setTouched((prev) => ({...prev, token: true}))}
                />
                <p id="bearer-token-hint" className="mt-1 text-[10px] leading-4 text-zinc-500">Sent as Authorization: Bearer &lt;token&gt;; held in memory only.</p>
                {hasBearerPrefix && <p className="mt-1 text-[10px] leading-4 text-amber-200">Enter the raw token without the &quot;Bearer &quot; prefix.</p>}
                {touched.token && tokenError && <p id="bearer-token-error" role="alert" className="mt-1 text-[10px] leading-4 text-red-300">{tokenError}</p>}
              </div>

              <div>
                <label htmlFor="controlled-actor-id" className="block text-[10px] font-bold uppercase text-zinc-400">
                  Actor ID <span className="text-amber-300">*</span>
                </label>
                <input
                  id="controlled-actor-id"
                  type="text"
                  maxLength={128}
                  autoComplete="off"
                  spellCheck={false}
                  placeholder="e.g. laboratory-user"
                  value={actorId}
                  aria-required="true"
                  aria-invalid={Boolean((touched.actorId || trimmedActorId.length > 0) && actorIdError)}
                  aria-describedby={((touched.actorId || trimmedActorId.length > 0) && actorIdError) ? 'actor-id-error actor-id-hint' : 'actor-id-hint'}
                  className={cn(
                    'mt-1.5 min-w-0 w-full rounded-md border bg-black/40 px-3 py-2.5 font-mono text-xs text-zinc-200 focus:border-blue-500/60',
                    (touched.actorId || trimmedActorId.length > 0) && actorIdError ? 'border-red-500/60' : 'border-white/10',
                  )}
                  onChange={(event) => setActorId(event.target.value)}
                  onBlur={() => setTouched((prev) => ({...prev, actorId: true}))}
                />
                <p id="actor-id-hint" className="mt-1 text-[10px] leading-4 text-zinc-500">Sent as X-Actor-ID: 1–128 chars, start with A–Z/a–z/0–9, allows . _ @ : -.</p>
                {(touched.actorId || trimmedActorId.length > 0) && actorIdError && <p id="actor-id-error" role="alert" className="mt-1 text-[10px] leading-4 text-red-300">{actorIdError}</p>}
              </div>
            </div>
          )}
        </section>

        <div className="my-6 h-px bg-white/5" />

        <section>
          <div className="mb-2 flex items-center gap-2"><SlidersHorizontal className="h-4 w-4 text-blue-400" /><h2 className="text-sm font-bold text-zinc-300">Inference controls</h2></div>
          {isControlled ? (
            <div className="mt-3 rounded-md border border-emerald-500/20 bg-emerald-500/5 p-3">
              <strong className="block text-xs text-emerald-200">Approved settings locked</strong>
              <p className="mt-2 text-[10px] leading-4 text-zinc-500">The checkpoint's verified postprocessing settings are enforced by the API and cannot be overridden here.</p>
            </div>
          ) : (
            <>
              <RangeControl label="Foreground threshold" value={options.maskThreshold} min={0.1} max={0.9} step={0.05} onChange={(value) => setOptions({...options, maskThreshold: value})} />
              <RangeControl label="Watershed peak threshold" value={options.peakThreshold} min={0.1} max={0.9} step={0.05} onChange={(value) => setOptions({...options, peakThreshold: value})} />
              <RangeControl label="Minimum nucleus area" value={options.minSize} min={1} max={100} step={1} onChange={(value) => setOptions({...options, minSize: value})} />
              <label className="mt-4 flex items-center justify-between gap-4 rounded-md border border-white/8 bg-black/20 p-3">
                <span><strong className="block text-xs text-zinc-300">Test-time augmentation</strong><small className="mt-1 block text-[10px] text-zinc-500">Four-view mask consensus</small></span>
                <input className="h-4 w-4 accent-blue-500" type="checkbox" checked={options.useTta} onChange={(event) => setOptions({...options, useTta: event.target.checked})} />
              </label>
            </>
          )}
        </section>
      </aside>

      <section className="relative flex min-h-[480px] min-w-0 flex-1 flex-col overflow-hidden rounded-lg border border-white/8 bg-[#141417] shadow-2xl sm:min-h-[640px] lg:min-h-0">
        <div className="pointer-events-none absolute inset-0 opacity-[0.035]" style={{backgroundImage: 'radial-gradient(circle at 2px 2px, white 1px, transparent 0)', backgroundSize: '32px 32px'}} />
        <div
          className={cn('relative z-10 flex flex-1 items-center justify-center p-6 transition-colors lg:p-12', isDragging && 'bg-blue-500/10')}
          onDragOver={(event) => { event.preventDefault(); setIsDragging(true); }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(event) => { event.preventDefault(); setIsDragging(false); selectFile(event.dataTransfer.files[0]); }}
        >
          <input ref={inputRef} className="hidden" type="file" accept="image/png,image/jpeg,image/tiff" onChange={(event) => selectFile(event.target.files?.[0])} />
          <div className="flex w-full max-w-lg flex-col items-center">
            {file ? (
              <div className="mb-6 w-full max-w-[360px]">
                <div className="relative aspect-square overflow-hidden rounded-lg border border-white/15 bg-black/50">
                  {previewUrl ? (
                    <img className="h-full w-full object-contain" src={previewUrl} alt="Selected specimen preview" />
                  ) : (
                    <div className="flex h-full w-full flex-col items-center justify-center gap-2 p-6 text-center text-zinc-400">
                      <FileImage className="h-10 w-10 text-blue-400/70" />
                      <span className="font-mono text-[11px] uppercase">Preview unavailable</span>
                      <span className="text-[10px] text-zinc-500">File is ready for server-side validation and analysis.</span>
                    </div>
                  )}
                  <button className="absolute right-3 top-3 grid h-9 w-9 place-items-center rounded-full border border-white/10 bg-black/80 text-white hover:bg-black" type="button" title="Remove image" aria-label="Remove image" onClick={() => setFile(null)}><X className="h-4 w-4" /></button>
                </div>
                <div className="mt-3 flex min-w-0 items-center gap-3 rounded-md border border-white/10 bg-black/30 p-3">
                  <FileImage className="h-5 w-5 shrink-0 text-blue-400" />
                  <span className="min-w-0 flex-1"><strong className="block truncate text-xs text-zinc-200">{file.name}</strong><small className="text-[10px] text-zinc-500">{(file.size / 1024).toFixed(1)} KB</small></span>
                  <button className="text-[10px] font-bold uppercase text-blue-400 hover:text-blue-300" type="button" onClick={() => inputRef.current?.click()}>Replace</button>
                </div>
              </div>
            ) : (
              <>
                <button className="mb-7 grid h-24 w-24 place-items-center rounded-full border border-blue-500/30 bg-blue-600/10 text-blue-400 shadow-[0_0_40px_rgba(59,130,246,0.12)] hover:bg-blue-600/15" type="button" title="Select pathology image" aria-label="Select pathology image" onClick={() => inputRef.current?.click()}><FolderOpen className="h-10 w-10" /></button>
                <h2 className="text-center text-3xl font-bold text-white">Load image patch</h2>
                <button className="mt-3 text-center font-mono text-sm leading-6 text-zinc-400 hover:text-white" type="button" onClick={() => inputRef.current?.click()}>Click or drag and drop a pathology image.<br /><span className="text-blue-400">Supported: PNG, JPEG, TIFF</span></button>
              </>
            )}

            {(fileError || analysisError) && <div role="alert" className="mt-5 flex max-w-md items-start gap-2 rounded-md border border-red-500/20 bg-red-500/10 p-3 text-xs text-red-300"><AlertTriangle className="h-4 w-4 shrink-0" /><span>{fileError ?? analysisError}</span></div>}
            {healthError && <div role="alert" className="mt-5 flex max-w-md items-center gap-2 rounded-md border border-amber-500/20 bg-amber-500/10 p-3 text-xs text-amber-200"><AlertTriangle className="h-4 w-4 shrink-0" /><span>{healthError || 'Inference API unavailable.'}</span><button type="button" className="ml-auto" title="Retry API connection" aria-label="Retry API connection" onClick={onRefreshHealth}><RefreshCw className="h-4 w-4" /></button></div>}
            {health && !health.ready && <div role="alert" className="mt-5 max-w-md rounded-md border border-amber-500/20 bg-amber-500/10 p-3 text-center font-mono text-[10px] text-amber-200">{health.status === 'invalid_checkpoint' ? 'Installed checkpoint failed validation. Replace it with a verified Attn-Dist-Net checkpoint artifact.' : health.status === 'configuration_error' ? (health.detail ?? 'Server runtime configuration is invalid or incomplete.') : 'Install outputs_v5_hover/checkpoints/best_calibrated.pt (or set ATTNDIST_CHECKPOINT) to enable inference.'}</div>}
            {file && health?.ready && validationMessages.length > 0 && <div role="status" className="mt-5 flex max-w-md items-start gap-2 rounded-md border border-amber-500/20 bg-amber-500/10 p-3 text-xs text-amber-200"><AlertTriangle className="h-4 w-4 shrink-0" /><span>{validationMessages.join(' ')}</span></div>}

            <motion.button
              whileHover={canAnalyze ? {scale: 1.02} : undefined}
              whileTap={canAnalyze ? {scale: 0.98} : undefined}
              className={cn('mt-8 flex min-h-12 items-center gap-3 rounded-full px-8 text-sm font-bold uppercase', canAnalyze ? 'bg-white text-black hover:bg-zinc-100' : 'cursor-not-allowed border border-white/5 bg-white/10 text-zinc-600')}
              type="button"
              disabled={!canAnalyze}
              onClick={() => {
                if (!file || !health?.ready) return;
                if (caseIdError || (isControlled && (tokenError || actorIdError))) {
                  setTouched({token: true, actorId: true});
                  return;
                }
                onAnalyze({
                  caseId: trimmedCaseId,
                  file,
                  options,
                  credentials: isControlled
                    ? {bearerToken: trimmedToken, actorId: trimmedActorId}
                    : undefined,
                });
              }}
            >
              <span>{health?.ready ? 'Initialize pipeline' : 'Checkpoint required'}</span>
              <ArrowRight className="h-4 w-4" />
            </motion.button>
          </div>
        </div>

        <footer className="relative z-10 m-4 flex flex-col gap-4 rounded-lg border border-white/10 bg-black/40 p-4 sm:flex-row sm:items-center sm:justify-between lg:m-6">
          <div className="flex items-center gap-3"><div className="grid h-10 w-10 place-items-center rounded-full border border-emerald-500/20 bg-emerald-500/10"><ShieldCheck className="h-5 w-5 text-emerald-400" /></div><div><strong className="text-sm text-white">{isControlled ? 'Controlled processing' : 'Local research processing'}</strong><p className="mt-1 text-[10px] font-mono uppercase text-emerald-400/80">Not cleared for diagnostic use</p></div></div>
          <div className="text-left sm:text-right"><div className="text-[10px] font-bold uppercase text-zinc-500">Runtime target</div><div className="mt-1 flex items-center gap-2 text-xs font-mono text-zinc-300 sm:justify-end">{health?.device === 'MPS' ? <Activity className="h-3.5 w-3.5 text-emerald-400" /> : <Cpu className="h-3.5 w-3.5 text-emerald-400" />}<span>{health?.device ?? 'Checking'}</span><span className="text-zinc-600">|</span><Gauge className="h-3.5 w-3.5 text-blue-400" /><span>{health?.checkpoint ?? (health?.ready ? (isControlled ? 'Locked artifact' : 'Verified checkpoint') : 'No checkpoint')}</span></div></div>
        </footer>
      </section>
    </motion.div>
  );
}
