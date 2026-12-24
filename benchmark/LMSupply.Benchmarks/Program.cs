using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Exporters;
using BenchmarkDotNet.Exporters.Csv;
using BenchmarkDotNet.Running;

namespace LMSupply.Benchmarks;

public static class Program
{
    public static int Main(string[] args)
    {
        // `generator` runs the Generator measurement (see GeneratorBench), which is not a BenchmarkDotNet suite.
        if (args.Length > 0 && args[0] == "generator")
            return GeneratorBench.RunAsync(args[1..]).GetAwaiter().GetResult();

        // `generator-direct` compares LocalGenerator with a llama-server started by hand (see GeneratorDirectBench).
        if (args.Length > 0 && args[0] == "generator-direct")
            return GeneratorDirectBench.RunAsync(args[1..]).GetAwaiter().GetResult();

        // `transcriber-wer` transcribes recordings with a known transcript (see TranscriberWerBench).
        if (args.Length > 0 && args[0] == "transcriber-wer")
            return TranscriberWerBench.RunAsync(args[1..]).GetAwaiter().GetResult();

        // `embedder-vectors` writes a retrieval test's vectors for a comparison with the original model (see EmbedderVectorsBench).
        if (args.Length > 0 && args[0] == "embedder-vectors")
            return EmbedderVectorsBench.RunAsync(args[1..]).GetAwaiter().GetResult();

        // Create custom config with report exporters
        var config = DefaultConfig.Instance
            .AddExporter(HtmlExporter.Default)
            .AddExporter(MarkdownExporter.GitHub)
            .AddExporter(CsvExporter.Default)
            .WithArtifactsPath(Path.Combine(Directory.GetCurrentDirectory(), "BenchmarkResults"));

        // Run with command line args support
        // Usage:
        //   dotnet run -c Release                    # Run all benchmarks
        //   dotnet run -c Release -- --filter *Embedder*  # Run only embedder benchmarks
        //   dotnet run -c Release -- --list flat     # List all benchmarks
        //   dotnet run -c Release -- generator --model <path.gguf>   # Generator options (GeneratorBench)
        BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args, config);
        return 0;
    }
}
