using AwesomeAssertions;
using LMSupply.Exceptions;
using LMSupply.Llama.Server;

namespace LMSupply.Llama.Tests.Server;

/// <summary>A model whose server runs out of GPU memory while starting is started again with less, or nothing, on the GPU.</summary>
public class GpuMemoryFallbackTests
{
    private static readonly LlamaServerConfig AllLayers = new() { ModelPath = "model.gguf", GpuLayers = -1 };

    private static InferenceBackendStartException OutOfMemory() => new(
        "llama-server failed to start", InferenceBackendStartStage.ExitedBeforeReady, exitCode: 1,
        startupLog: "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 179.27 MiB on device 0: cudaMalloc failed: out of memory");

    // Starts that need at most `fits` layers on the GPU; the attempts are recorded.
    private static async Task<(List<(int Layers, LlamaServerBackend Backend)> Attempts, LlamaServerConfig Started)> RunAsync(
        LlamaServerConfig config, int? layerCount, int fits, ExecutionProvider provider = ExecutionProvider.Auto)
    {
        var attempts = new List<(int, LlamaServerBackend)>();
        var (_, started) = await GpuMemoryFallback.StartAsync(
            config, LlamaServerBackend.Cuda12, provider, layerCount,
            (attempt, on) =>
            {
                attempts.Add((attempt.GpuLayers, on));
                var onGpu = attempt.GpuLayers < 0 ? int.MaxValue : attempt.GpuLayers;
                return on == LlamaServerBackend.Cpu || onGpu <= fits ? Task.FromResult("lease") : throw OutOfMemory();
            },
            TestContext.Current.CancellationToken);
        return (attempts, started);
    }

    [Fact]
    public async Task AModelLoadedWhole_RunsOnTheCpuNext()
    {
        var (attempts, started) = await RunAsync(AllLayers, layerCount: null, fits: 0);

        attempts.Should().Equal((-1, LlamaServerBackend.Cuda12), (0, LlamaServerBackend.Cpu));
        started.AdditionalArgs.Should().Equal("--device", "none");
    }

    [Fact]
    public async Task AModelWithALayerCount_GoesDownInSteps_FromAllItsLayers()
    {
        var (attempts, started) = await RunAsync(AllLayers, layerCount: 28, fits: 10);

        attempts.Select(a => a.Layers).Should().Equal(-1, 21, 10);
        attempts.Should().OnlyContain(a => a.Backend == LlamaServerBackend.Cuda12);
        started.AdditionalArgs.Should().BeNull();
    }

    [Fact]
    public async Task WhenNoLayerFits_TheModelRunsOnTheCpu()
    {
        var (attempts, _) = await RunAsync(AllLayers, layerCount: 28, fits: 0);

        attempts.Select(a => a.Layers).Should().Equal(-1, 21, 10, 5, 2, 1, 0);
        attempts[^1].Backend.Should().Be(LlamaServerBackend.Cpu);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(28)]
    public async Task AGpuTheCallerNamed_IsNotSwappedForTheCpu(int? layerCount)
    {
        var start = () => RunAsync(AllLayers, layerCount, fits: 0, ExecutionProvider.Cuda);

        await start.Should().ThrowAsync<InferenceBackendStartException>();
    }

    [Fact]
    public async Task AGpuTheCallerNamed_StillTakesFewerLayers()
    {
        var (attempts, _) = await RunAsync(AllLayers, layerCount: 28, fits: 5, ExecutionProvider.Cuda);

        attempts.Select(a => a.Layers).Should().Equal(-1, 21, 10, 5);
    }

    [Fact]
    public async Task AStartThatFits_IsTheOnlyOne()
    {
        var (attempts, started) = await RunAsync(AllLayers, layerCount: 28, fits: int.MaxValue);

        attempts.Should().ContainSingle();
        started.Should().BeSameAs(AllLayers);
    }

    [Theory]
    [InlineData(LlamaServerBackend.Cuda12, "unknown model architecture")]
    [InlineData(LlamaServerBackend.Cpu, "out of memory")]
    public async Task AnotherFailure_AndOneOnTheCpu_IsNotTriedAgain(LlamaServerBackend backend, string log)
    {
        var attempts = 0;

        var start = () => GpuMemoryFallback.StartAsync<string>(
            AllLayers, backend, ExecutionProvider.Auto, 28,
            (_, _) =>
            {
                attempts++;
                throw new InferenceBackendStartException("failed", InferenceBackendStartStage.ExitedBeforeReady, startupLog: log);
            },
            TestContext.Current.CancellationToken);

        await start.Should().ThrowAsync<InferenceBackendStartException>();
        attempts.Should().Be(1);
    }

    [Fact]
    public async Task ACancelledLoad_IsNotTriedAgain()
    {
        using var cancelled = new CancellationTokenSource();
        var attempts = 0;

        var start = () => GpuMemoryFallback.StartAsync<string>(
            AllLayers, LlamaServerBackend.Cuda12, ExecutionProvider.Auto, null,
            (_, _) =>
            {
                attempts++;
                cancelled.Cancel();
                throw OutOfMemory();
            },
            cancelled.Token);

        await start.Should().ThrowAsync<InferenceBackendStartException>();
        attempts.Should().Be(1);
    }

    [Theory]
    [InlineData("CUDA error: out of memory")]
    [InlineData("CUDA_ERROR_OUT_OF_MEMORY")]
    [InlineData("vk::Device::allocateMemory: ErrorOutOfDeviceMemory")]
    [InlineData("Could not allocate 2048 MiB")]
    [InlineData("ggml_backend_cuda_buffer_type_alloc_buffer: failed to alloc")]
    [InlineData("Error: Out of Memory while loading model")]
    public void IsOutOfGpuMemory_TrueForGpuOomMessages(string message)
    {
        var ex = new InvalidOperationException(message);
        GpuMemoryFallback.IsOutOfGpuMemory(ex).Should().BeTrue();
    }

    [Theory]
    [InlineData("Connection refused")]
    [InlineData("File not found")]
    [InlineData("Invalid model format")]
    [InlineData("Server startup timeout")]
    [InlineData("")]
    public void IsOutOfGpuMemory_FalseForNonOomErrors(string message)
    {
        var ex = new InvalidOperationException(message);
        GpuMemoryFallback.IsOutOfGpuMemory(ex).Should().BeFalse();
    }

    [Fact]
    public void IsOutOfGpuMemory_ReadsTheStartupLogOfAServerThatFailedToStart()
    {
        // The retry with fewer GPU layers keys on what the server wrote while starting, not on how the message renders it.
        var ex = new LMSupply.Exceptions.InferenceBackendStartException(
            "llama-server failed to start", LMSupply.Exceptions.InferenceBackendStartStage.ExitedBeforeReady,
            exitCode: 1, startupLog: "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4096 MiB on device 0: cudaMalloc failed: out of memory");

        GpuMemoryFallback.IsOutOfGpuMemory(ex).Should().BeTrue();
    }
}
