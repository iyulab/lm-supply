using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using LMSupply.Generator;
using LMSupply.Generator.Abstractions;
using LMSupply.Generator.Models;

namespace LMSupply.Benchmarks;

/// <summary>
/// Compares a GGUF model through <see cref="LocalGenerator"/> with the same file on a llama-server started by hand: what
/// the library's launch settings and its client add to, or take from, the time a caller waits.
/// </summary>
/// <remarks>
/// Not a BenchmarkDotNet suite. Both servers are up at once and get the same prompts by turns, the first one changing every
/// time, so heat and other load fall on all. <c>direct-same-sampling</c> sends the sampling values the library sends (its
/// defaults), <c>direct</c> only the temperature. The hand-started server is the binary LMSupply itself runs, with only the
/// model, the context, one slot and <c>-ngl</c>; it is called with a plain <see cref="HttpClient"/>.
/// <code>
/// dotnet run -c Release -- generator-direct --model &lt;path.gguf&gt;
///     [--prompts 24] [--max-tokens 128] [--context 4096] [--gpu-layers 99] [--out results.csv]
/// </code>
/// </remarks>
public static class GeneratorDirectBench
{
    private sealed record Sample(double FirstTokenMs, double TotalMs, int Tokens, double? ServerPromptMs, double? ServerDecodeMs)
    {
        /// <summary>Tokens after the first per second, as the caller sees them.</summary>
        public double Rate => (Tokens - 1) / (TotalMs - FirstTokenMs) * 1000;

        /// <summary>What the caller waited beyond the server's own time for the prompt and the tokens.</summary>
        public double? OutsideServerMs => TotalMs - ServerPromptMs - ServerDecodeMs;
    }

    public static async Task<int> RunAsync(string[] args)
    {
        string? model = null, output = null;
        int prompts = 24, maxTokens = 128, context = 4096, gpuLayers = 99;
        for (var i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value.");
            int Number() => int.Parse(Next(), CultureInfo.InvariantCulture);
            switch (args[i])
            {
                case "--model": model = Next(); break;
                case "--out": output = Next(); break;
                case "--prompts": prompts = Number(); break;
                case "--max-tokens": maxTokens = Number(); break;
                case "--context": context = Number(); break;
                case "--gpu-layers": gpuLayers = Number(); break;
                default: throw new ArgumentException($"Unknown argument {args[i]}.");
            }
        }

        if (model is null)
        {
            Console.Error.WriteLine("generator-direct: --model <path.gguf> is required.");
            return 2;
        }

        var promptSet = GeneratorBench.Prompts(prompts);
        var before = GeneratorBench.ServerIds();
        await using var generator = await LocalGenerator.LoadAsync(model, new GeneratorOptions { MaxContextLength = context });
        var binary = GeneratorBench.ServerIds().Except(before).Select(id => Process.GetProcessById(id).MainModule?.FileName).FirstOrDefault()
            ?? throw new InvalidOperationException("The load started no llama-server of its own; stop other users of the pool and try again.");

        var port = FreePort();
        var start = new ProcessStartInfo(binary) { RedirectStandardError = true, RedirectStandardOutput = true, UseShellExecute = false };
        foreach (var argument in (string[])["-m", model, "-c", $"{context}", "-np", "1", "-ngl", $"{gpuLayers}", "--host", "127.0.0.1", "--port", $"{port}"])
        {
            start.ArgumentList.Add(argument);
        }

        using var server = Process.Start(start)!;
        try
        {
            server.OutputDataReceived += (_, _) => { };
            server.ErrorDataReceived += (_, _) => { };
            server.BeginOutputReadLine();
            server.BeginErrorReadLine();
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}"), Timeout = TimeSpan.FromMinutes(5) };
            await WaitUntilReadyAsync(http, server);

            await ThroughLibraryAsync(generator, "Say hello.", maxTokens);
            await DirectAsync(http, "Say hello.", maxTokens, librarySampling: false);

            (string Name, Func<string, Task<Sample>> Run, List<Sample> Samples)[] ways =
            [
                ("lmsupply", prompt => ThroughLibraryAsync(generator, prompt, maxTokens), []),
                ("direct-same-sampling", prompt => DirectAsync(http, prompt, maxTokens, librarySampling: true), []),
                ("direct", prompt => DirectAsync(http, prompt, maxTokens, librarySampling: false), []),
            ];
            for (var i = 0; i < promptSet.Length; i++)
            {
                for (var turn = 0; turn < ways.Length; turn++)
                {
                    var way = ways[(i + turn) % ways.Length];
                    way.Samples.Add(await way.Run(promptSet[i]));
                }
            }

            Console.WriteLine($"{Path.GetFileName(model)} · {binary}");
            foreach (var way in ways)
            {
                Print(way.Name, way.Samples);
            }

            if (output is not null)
            {
                var csv = new StringBuilder("path,prompt,first_token_ms,total_ms,tokens,tok_s,server_prompt_ms,server_decode_ms\n");
                foreach (var (name, samples) in ways.Select(way => (way.Name, way.Samples)))
                {
                    for (var i = 0; i < samples.Count; i++)
                    {
                        var s = samples[i];
                        csv.Append(CultureInfo.InvariantCulture,
                            $"{name},{i},{s.FirstTokenMs:0.0},{s.TotalMs:0.0},{s.Tokens},{s.Rate:0.0},{s.ServerPromptMs:0.0},{s.ServerDecodeMs:0.0}\n");
                    }
                }

                await File.WriteAllTextAsync(output, csv.ToString());
            }

            return 0;
        }
        finally
        {
            if (!server.HasExited)
            {
                server.Kill(entireProcessTree: true);
                await server.WaitForExitAsync();
            }
        }
    }

    private static void Print(string name, List<Sample> samples) => Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
        $"{name,-20} first token {Median(samples, s => s.FirstTokenMs),6:0.0} ms · {Median(samples, s => s.Rate),6:0.0} tok/s · " +
        $"server prompt {Median(samples, s => s.ServerPromptMs),6:0.0} ms · server {Median(samples, s => s.Tokens * 1000 / s.ServerDecodeMs),6:0.0} tok/s · " +
        $"outside the server {Median(samples, s => s.OutsideServerMs),5:0.0} ms · {samples.Sum(s => s.Tokens)} tokens"));

    private static double? Median(List<Sample> samples, Func<Sample, double?> value)
        => GeneratorBench.Median([.. samples.Select(value).OfType<double>()]);

    private static async Task<Sample> ThroughLibraryAsync(IGeneratorModel generator, string prompt, int maxTokens)
    {
        var options = new GenerationOptions { MaxTokens = maxTokens, Temperature = 0f, Thinking = ThinkingMode.Off };
        var watch = Stopwatch.StartNew();
        double? first = null;
        var tokens = 0;
        GenerationTimings? timings = null;
        await foreach (var chunk in generator.GenerateChatStreamAsync([ChatMessage.User(prompt)], options))
        {
            if (!string.IsNullOrEmpty(chunk.Text))
            {
                first ??= watch.Elapsed.TotalMilliseconds;
            }

            tokens = chunk.Usage?.CompletionTokens ?? tokens;
            timings = chunk.Timings ?? timings;
        }

        return new Sample(first ?? double.NaN, watch.Elapsed.TotalMilliseconds, tokens,
            timings?.PromptDuration?.TotalMilliseconds, timings?.CompletionDuration?.TotalMilliseconds);
    }

    private static async Task<Sample> DirectAsync(HttpClient http, string prompt, int maxTokens, bool librarySampling)
    {
        var body = new Dictionary<string, object>
        {
            ["messages"] = new[] { new { role = "user", content = prompt } },
            ["max_tokens"] = maxTokens,
            ["temperature"] = 0,
            ["stream"] = true,
            ["stream_options"] = new { include_usage = true },
            ["chat_template_kwargs"] = new { enable_thinking = false },
        };
        if (librarySampling)
        {
            var defaults = new GenerationOptions();
            body["top_p"] = defaults.TopP;
            body["top_k"] = defaults.TopK;
            body["min_p"] = defaults.MinP;
            body["repeat_penalty"] = defaults.RepetitionPenalty;
        }

        var watch = Stopwatch.StartNew();
        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
        {
            Content = JsonContent.Create(body),
        };
        using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        response.EnsureSuccessStatusCode();
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync());

        double? first = null, promptMs = null, decodeMs = null;
        var tokens = 0;
        while (await reader.ReadLineAsync() is { } line)
        {
            if (!line.StartsWith("data: {", StringComparison.Ordinal))
            {
                continue;
            }

            using var json = JsonDocument.Parse(line.AsMemory(6));
            var root = json.RootElement;
            if (first is null && root.TryGetProperty("choices", out var choices) && choices.GetArrayLength() > 0
                && choices[0].GetProperty("delta").TryGetProperty("content", out var content) && content.GetString() is { Length: > 0 })
            {
                first = watch.Elapsed.TotalMilliseconds;
            }

            if (root.TryGetProperty("usage", out var usage) && usage.ValueKind == JsonValueKind.Object)
            {
                tokens = usage.GetProperty("completion_tokens").GetInt32();
            }

            if (root.TryGetProperty("timings", out var timings))
            {
                promptMs = timings.GetProperty("prompt_ms").GetDouble();
                decodeMs = timings.GetProperty("predicted_ms").GetDouble();
            }
        }

        return new Sample(first ?? double.NaN, watch.Elapsed.TotalMilliseconds, tokens, promptMs, decodeMs);
    }

    private static async Task WaitUntilReadyAsync(HttpClient http, Process server)
    {
        for (var clock = Stopwatch.StartNew(); clock.Elapsed < TimeSpan.FromMinutes(3);)
        {
            if (server.HasExited)
            {
                throw new InvalidOperationException($"The hand-started llama-server ended with exit code {server.ExitCode}.");
            }

            try
            {
                using var health = await http.GetAsync("/health");
                if (health.IsSuccessStatusCode)
                {
                    return;
                }
            }
            catch (HttpRequestException)
            {
            }

            await Task.Delay(200);
        }

        throw new TimeoutException("The hand-started llama-server was not ready in 3 minutes.");
    }

    private static int FreePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }
}
