using LMSupply.Core.Download;
using LMSupply.Exceptions;
using LMSupply.Generator.Models;

namespace LMSupply.Generator.Internal;

/// <summary>What images in messages need: a projector file beside a GGUF model, and a refusal where there is none.</summary>
internal static class ImageInput
{
    internal const string NoProjector =
        "it was loaded without an image projector. Load it with GeneratorOptions.ImageInput = true, which downloads the projector " +
        "of the model's repository, or set LlamaOptions.MultimodalProjector to a projector file.";

    internal const string OnnxGenerator =
        "an ONNX generator model takes text only. Load a GGUF model that has an image projector, with GeneratorOptions.ImageInput = true.";

    /// <summary>Refuses a request with an image, which the model would otherwise answer without having seen it.</summary>
    internal static void ThrowIfAnyImage(IEnumerable<ChatMessage> messages, string modelId, string reason)
    {
        if (messages.Any(m => m.IsMultimodal))
            throw new ImageInputNotSupportedException($"'{modelId}' cannot read the image in this request: {reason}", modelId);
    }

    /// <summary>
    /// The projector to use of the files a repository or a folder offers: 16-bit first, the precision publishers convert the
    /// vision weights at, then 8-bit, then the smallest. Null when there is none.
    /// </summary>
    internal static string? ChooseProjector(IEnumerable<(string Name, long Size)> files)
    {
        var projectors = files
            .Where(f => f.Name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) && SingleFileGgufDownloader.IsProjectorSidecar(f.Name))
            .OrderBy(f => f.Size)
            .ThenBy(f => f.Name, StringComparer.OrdinalIgnoreCase)
            .ToList();

        foreach (var precision in (string[])["-F16", "_F16", ".F16", "BF16", "Q8_0"])
        {
            if (projectors.FirstOrDefault(f => f.Name.Contains(precision, StringComparison.OrdinalIgnoreCase)) is { Name: { } name })
                return name;
        }

        return projectors.FirstOrDefault().Name;
    }

    /// <summary>The projector beside a local model file.</summary>
    /// <exception cref="ModelNotFoundException">There is none, or not the one named.</exception>
    internal static string FindBeside(string modelPath, string? fileName)
    {
        var directory = File.Exists(modelPath) ? Path.GetDirectoryName(Path.GetFullPath(modelPath))! : modelPath;
        var name = fileName ?? ChooseProjector(new DirectoryInfo(directory).EnumerateFiles("*.gguf").Select(f => (f.Name, f.Length)));
        if (name is not null && File.Exists(Path.Combine(directory, name)))
            return Path.Combine(directory, name);

        throw new ModelNotFoundException(
            $"No image projector {(fileName is null ? "(mmproj-*.gguf)" : $"'{fileName}'")} beside '{modelPath}', so the model cannot be loaded for image input.",
            modelPath);
    }
}
