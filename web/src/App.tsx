import {AnimatePresence} from 'motion/react';
import {useCallback, useEffect, useRef, useState} from 'react';
import {analyzeImage, getHealth} from './api';
import {AppHeader} from './components/AppHeader';
import {DashboardView} from './components/DashboardView';
import {ProcessingView} from './components/ProcessingView';
import {UploadView} from './components/UploadView';
import {renderSafeImagePreview} from './preview';
import type {AnalysisRequest, AnalysisResult, AppState, HealthStatus} from './types';

export default function App() {
  const [appState, setAppState] = useState<AppState>('idle');
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [request, setRequest] = useState<AnalysisRequest | null>(null);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      setHealthError(null);
      setHealth(await getHealth());
    } catch (error) {
      setHealthError(error instanceof Error ? error.message : 'Inference API unavailable');
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => () => {
    controllerRef.current?.abort();
  }, []);

  const clearAnalysis = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    setSourceUrl(null);
    setRequest(null);
    setResult(null);
    setAnalysisError(null);
    setAppState('idle');
  }, []);

  const runAnalysis = useCallback(async (nextRequest: AnalysisRequest) => {
    controllerRef.current?.abort();

    const controller = new AbortController();
    controllerRef.current = controller;
    setSourceUrl(null);
    void renderSafeImagePreview(nextRequest.file).then((url) => {
      if (!controller.signal.aborted) setSourceUrl(url);
    });
    setRequest({
      caseId: nextRequest.caseId,
      file: nextRequest.file,
      options: nextRequest.options,
    });
    setResult(null);
    setAnalysisError(null);
    setAppState('processing');

    try {
      const nextResult = await analyzeImage(
        nextRequest.caseId,
        nextRequest.file,
        nextRequest.options,
        health?.operating_mode ?? 'invalid',
        controller.signal,
        nextRequest.credentials,
      );
      if (controller.signal.aborted) return;
      setResult(nextResult);
      setAppState('results');
    } catch (error) {
      if (controller.signal.aborted) return;
      setAnalysisError(error instanceof Error ? error.message : 'Analysis failed');
      setSourceUrl(null);
      setRequest(null);
      setAppState('idle');
    } finally {
      if (controllerRef.current === controller) controllerRef.current = null;
    }
  }, [health?.operating_mode]);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden border border-white/5 bg-[#090a0c]">
      <AppHeader appState={appState} health={health} onNewCase={clearAnalysis} />
      <div className="relative flex-1 overflow-hidden">
        <AnimatePresence mode="wait">
          {appState === 'idle' && (
            <UploadView
              key="upload"
              health={health}
              healthError={healthError}
              analysisError={analysisError}
              onAnalyze={(nextRequest) => void runAnalysis(nextRequest)}
              onRefreshHealth={() => void refreshHealth()}
            />
          )}
          {appState === 'processing' && request && (
            <ProcessingView
              key="processing"
              caseId={request.caseId}
              fileName={request.file.name}
              imageUrl={sourceUrl}
              health={health}
            />
          )}
          {appState === 'results' && request && result && (
            <DashboardView
              key="results"
              result={result}
              sourceUrl={sourceUrl}
              caseId={request.caseId}
              fileName={request.file.name}
              health={health}
              onReset={clearAnalysis}
            />
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
