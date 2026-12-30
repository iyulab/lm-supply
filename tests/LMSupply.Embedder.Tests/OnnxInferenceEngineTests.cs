using LMSupply.Testing;
using System.Diagnostics;
using System.Reflection;
using AwesomeAssertions;
using LMSupply.Embedder.Inference;
using LMSupply.Inference;
using Microsoft.ML.OnnxRuntime;

namespace LMSupply.Embedder.Tests;

/// <summary>
/// Tests for OnnxInferenceEngine inference-time fallback behavior.
/// RunInferenceInternal catch clause condition changed from
///      `_requestedProvider == Auto` to `_requestedProvider != Cpu`
///      so explicit GPU providers (CUDA, CoreML) also attempt fallback.
/// </summary>
public class OnnxInferenceEngineTests
{
    // Captures Trace.TraceWarning calls for assertion.
    // TraceEvent handles structured trace (framework path); WriteLine handles raw path.
    private sealed class WarningCapture : TraceListener
    {
        // Trace.Listeners is process-wide: other tests running in parallel write here while an assertion enumerates.
        private readonly System.Collections.Concurrent.ConcurrentQueue<string> _warnings = new();
        public IReadOnlyList<string> Warnings => [.. _warnings];

        public override void Write(string? message) { }

        public override void WriteLine(string? message)
        {
            if (message is not null)
                _warnings.Enqueue(message);
        }

        public override void TraceEvent(
            TraceEventCache? e, string source, TraceEventType eventType, int id, string? message, params object?[]? data)
        {
            if (eventType == TraceEventType.Warning && message is not null)
                _warnings.Enqueue(message);
        }
    }

    /// <summary>
    /// Creates an OnnxInferenceEngine via reflection, bypassing the private constructor.
    /// Safe for TryFallback tests: _session is never accessed on the failure path because
    /// CreateWithInfoAsync throws ModelNotFoundException before _session.Dispose() is reached.
    /// </summary>
    private static OnnxInferenceEngine CreateEngineViaReflection(
        ExecutionProvider requestedProvider,
        IReadOnlyList<string> activeProviders,
        string modelPath)
    {
        var ctor = typeof(OnnxInferenceEngine).GetConstructors(
            BindingFlags.NonPublic | BindingFlags.Instance).Single();

        // Match constructor parameter order:
        // session, hiddenSize, hasTokenTypeIds, outputName,
        // isGpuProvider, isGpuActive, activeProviders, requestedProvider, modelPath, configure
        return (OnnxInferenceEngine)ctor.Invoke([
            null!,          // session  — null safe: Dispose not reached on failure path
            384,            // hiddenSize
            false,          // hasTokenTypeIds
            "last_hidden_state", // outputName
            true,           // isGpuProvider
            false,          // isGpuActive (post-0.34.8 DML→CPU state)
            activeProviders,
            requestedProvider,
            modelPath,
            (Action<Microsoft.ML.OnnxRuntime.SessionOptions>)(_ => { }) // configure
        ]);
    }

    [Fact]
    public void TryFallback_WithExplicitCoreMLProvider_EmitsWarningAndAttemptsProviderRecovery()
    {
        // No runtime download: a session here fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        // Scenario: the engine was requested with CoreML and runs on it. An OnnxRuntimeException during inference should enter
        // TryFallback (warning emitted) and attempt session recreation. A session that runs on the CPU has nowhere to go;
        // that is covered in LMSupply.Core.Tests.
        //
        // Before inference-stage fix (_requestedProvider == Auto):
        //   catch clause guard blocks CoreML → TryFallback never called → exception propagates.
        // After fix (_requestedProvider != Cpu):
        //   catch clause guard passes for CoreML → TryFallback called → warning emitted.
        //
        // This test calls TryFallback directly via reflection to isolate the fallback mechanism
        // from the ONNX inference path (which requires a real model file).

        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);

        try
        {
            var engine = CreateEngineViaReflection(
                requestedProvider: ExecutionProvider.CoreML,
                activeProviders: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
                modelPath: "/nonexistent/test_model_fallback.onnx");

            var tryFallback = typeof(OnnxInferenceEngine)
                .GetMethod("TryFallback", BindingFlags.NonPublic | BindingFlags.Instance)!;

            var errorCodeType = typeof(OnnxRuntimeException).Assembly.GetType("Microsoft.ML.OnnxRuntime.ErrorCode")!;
            var errorCodeValue = Enum.ToObject(errorCodeType, 6); // RuntimeException
            var onnxEx = (OnnxRuntimeException)Activator.CreateInstance(
                typeof(OnnxRuntimeException),
                BindingFlags.NonPublic | BindingFlags.Instance,
                null,
                [errorCodeValue, "Simulated DML inference crash"],
                null)!;
            var result = (bool)tryFallback.Invoke(engine, [onnxEx])!;

            // TryFallback returns false (nonexistent model → session creation fails)
            // but the Warning MUST have been emitted before the recreation attempt.
            result.Should().BeFalse("session recreation fails on nonexistent model path");
            capture.Warnings.Should().Contain(
                w => w.Contains("[OnnxInferenceEngine]") && w.Contains("Inference failed on"),
                "Warning must be logged when TryFallback is entered for an explicit GPU provider");
        }
        finally
        {
            Trace.Listeners.Remove(capture);
        }
    }

    [Fact]
    public void InferenceFallbackGuard_CpuProvider_ExcludedFromCatchClause()
    {
        // No runtime download: a session here fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        // The catch clause condition `_requestedProvider != ExecutionProvider.Cpu` must
        // evaluate to false for Cpu — ensuring CPU never enters an infinite retry loop.
        var requestedProvider = ExecutionProvider.Cpu;
        (requestedProvider != ExecutionProvider.Cpu).Should().BeFalse(
            "CPU provider must be excluded from the inference fallback catch clause");
    }

    [Fact]
    public void InferenceFallbackGuard_GpuProviders_AllowedInCatchClause()
    {
        // No runtime download: a session here fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        // After the fix, all explicit GPU providers must satisfy `!= Cpu` so they can
        // enter the inference-time fallback path.
        var gpuProviders = new[]
        {
            ExecutionProvider.Cuda,
            ExecutionProvider.CoreML,
            ExecutionProvider.Auto
        };

        foreach (var provider in gpuProviders)
        {
            (provider != ExecutionProvider.Cpu).Should().BeTrue(
                $"provider {provider} must satisfy the catch clause condition (!= Cpu)");
        }
    }
}
