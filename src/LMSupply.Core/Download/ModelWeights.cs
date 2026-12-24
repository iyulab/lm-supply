using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using LMSupply.Download;

namespace LMSupply.Core.Download;

/// <summary>
/// The files that hold a model's weights — a GGUF file (every part of a split one), or an ONNX file and every external-data file its graph names — as
/// they were when the model was loaded, and the fingerprint of their content.
/// </summary>
internal sealed partial class ModelWeights
{
    private readonly IReadOnlyList<Stamp> _files;

    private ModelWeights(IReadOnlyList<Stamp> files) => _files = files;

    /// <summary>The files, the model file first and its external data after it by name.</summary>
    public IReadOnlyList<string> Files => _files.Select(f => f.Path).ToList();

    /// <summary>
    /// Notes which files hold the weights of <paramref name="modelPath"/>, with their sizes and times. Reads the structure
    /// of an ONNX graph, not the weights.
    /// </summary>
    /// <exception cref="InvalidDataException">An <c>.onnx</c> file is not a readable ONNX model.</exception>
    /// <exception cref="IOException">A file the graph names is missing or cannot be read.</exception>
    public static ModelWeights Of(string modelPath)
    {
        var files = new List<string> { modelPath };
        if (modelPath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase))
        {
            var directory = Path.GetDirectoryName(Path.GetFullPath(modelPath))!;
            files.AddRange(OnnxExternalData.LocationsIn(modelPath).Select(location => Path.Combine(directory, location)));
        }

        else if (GgufPart().Match(modelPath) is { Success: true } part)
        {
            // llama-server is given the first part and reads the others beside it.
            var count = int.Parse(part.Groups["count"].ValueSpan, CultureInfo.InvariantCulture);
            files = Enumerable.Range(1, count)
                .Select(i => string.Create(CultureInfo.InvariantCulture, $"{part.Groups["stem"].Value}-{i:D5}-of-{count:D5}.gguf"))
                .ToList();
        }

        return new ModelWeights(files.Select(Stamp.Of).ToList());
    }

    [GeneratedRegex(@"^(?<stem>.+)-\d{5}-of-(?<count>\d{5})\.gguf$", RegexOptions.IgnoreCase | RegexOptions.Singleline)]
    private static partial Regex GgufPart();

    /// <summary>
    /// For one file, the SHA-256 of its content, in lower-case hex; for several, the SHA-256 of their digests, one per
    /// line. A file in the Hugging Face hub cache that is stored under its SHA-256 is read once, and not again when its
    /// content was checked while it was downloaded (<see cref="VerifiedBlobs"/>).
    /// </summary>
    /// <exception cref="InvalidOperationException">A file was replaced or changed after the model was loaded.</exception>
    public async Task<string> FingerprintAsync(CancellationToken cancellationToken)
    {
        var digests = new List<string>(_files.Count);
        foreach (var file in _files)
        {
            if (Stamp.Of(file.Path) != file)
            {
                throw new InvalidOperationException(
                    $"'{file.Path}' changed after the model was loaded, so its content no longer says what the loaded model is. Load the model again.");
            }

            digests.Add(await DigestAsync(file.Content, cancellationToken).ConfigureAwait(false));
        }

        return digests.Count == 1
            ? digests[0]
            : Convert.ToHexStringLower(SHA256.HashData(Encoding.ASCII.GetBytes(string.Join('\n', digests))));
    }

    private static async Task<string> DigestAsync(string contentPath, CancellationToken cancellationToken)
    {
        var name = HubDigest(contentPath);
        if (name is not null && VerifiedBlobs.Contains(contentPath))
            return name;

        var digest = await HashAsync(contentPath, cancellationToken).ConfigureAwait(false);
        if (name == digest)
        {
            VerifiedBlobs.Add(contentPath);
        }
        else if (name is not null)
        {
            Trace.TraceWarning(
                $"[ModelWeights] '{contentPath}' is named by a SHA-256 its content does not have ({digest}): the file is damaged or was replaced. Delete it to download it again.");
        }

        return digest;
    }

    // The hub cache names a Git LFS file's blob by its SHA-256 (64 hex) and a Git file's by its Git id (40 hex).
    private static string? HubDigest(string contentPath)
    {
        var name = Path.GetFileName(contentPath);
        return name.Length == 64 && name.All(char.IsAsciiHexDigit)
               && Path.GetFileName(Path.GetDirectoryName(contentPath)) == "blobs"
            ? name.ToLowerInvariant()
            : null;
    }

    private static async Task<string> HashAsync(string path, CancellationToken cancellationToken)
    {
        await using var stream = new FileStream(
            path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1 << 20, FileOptions.Asynchronous | FileOptions.SequentialScan);
        return Convert.ToHexStringLower(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false));
    }

    /// <summary>A file, where its content is when it is a link, and what tells one content there from another.</summary>
    private sealed record Stamp(string Path, string Content, long Length, DateTime LastWriteUtc)
    {
        public static Stamp Of(string path)
        {
            var info = new FileInfo(path);
            var content = info.LinkTarget is null ? info : info.ResolveLinkTarget(returnFinalTarget: true) as FileInfo;
            return content is { Exists: true }
                ? new Stamp(path, content.FullName, content.Length, content.LastWriteTimeUtc)
                : throw new FileNotFoundException($"The weights file '{path}' does not exist or is a link to a missing file.", path);
        }
    }
}

/// <summary>
/// Reads from an ONNX file the external-data files its tensors name, by walking the protobuf structure; the bytes of
/// weights stored inside the file are skipped, not read.
/// </summary>
internal static class OnnxExternalData
{
    private enum Message { Model, Function, Graph, Node, Attribute, Tensor, SparseTensor, Entry, Other }

    /// <summary>The distinct locations, relative to the model's directory, in ordinal order.</summary>
    /// <exception cref="InvalidDataException">The file is not a readable ONNX model.</exception>
    public static IReadOnlyList<string> LocationsIn(string onnxPath)
    {
        using var stream = new FileStream(onnxPath, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 64 * 1024);
        var locations = new SortedSet<string>(StringComparer.Ordinal);
        Walk(stream, stream.Length, Message.Model, locations);
        return [.. locations];
    }

    // The fields of onnx.proto that lead to a TensorProto's external_data.
    private static Message Child(Message parent, long field) => (parent, field) switch
    {
        (Message.Model, 7) => Message.Graph,
        (Message.Model, 25) => Message.Function,
        (Message.Function, 7) or (Message.Graph, 1) => Message.Node,
        (Message.Graph, 5) => Message.Tensor,
        (Message.Graph, 15) => Message.SparseTensor,
        (Message.Node, 5) or (Message.Function, 11) => Message.Attribute,
        (Message.Attribute, 5 or 10) => Message.Tensor,
        (Message.Attribute, 6 or 11) => Message.Graph,
        (Message.Attribute, 22 or 23) => Message.SparseTensor,
        (Message.SparseTensor, 1 or 2) => Message.Tensor,
        (Message.Tensor, 13) => Message.Entry,
        _ => Message.Other,
    };

    private static void Walk(Stream stream, long end, Message message, SortedSet<string> locations)
    {
        string? key = null, value = null;
        while (stream.Position < end)
        {
            var tag = ReadVarint(stream);
            var field = (long)(tag >> 3);
            switch (tag & 7)
            {
                case 0:
                    ReadVarint(stream);
                    break;
                case 1:
                    Skip(stream, 8, end);
                    break;
                case 5:
                    Skip(stream, 4, end);
                    break;
                case 2:
                    var length = ReadVarint(stream);
                    if (length > (ulong)(end - stream.Position))
                        throw Malformed(stream);

                    var child = Child(message, field);
                    if (message == Message.Entry && field is 1 or 2)
                    {
                        var text = ReadText(stream, (int)length);
                        if (field == 1) key = text; else value = text;
                    }
                    else if (child == Message.Other)
                    {
                        Skip(stream, (long)length, end);
                    }
                    else
                    {
                        Walk(stream, stream.Position + (long)length, child, locations);
                    }

                    break;
                default:
                    throw Malformed(stream);
            }
        }

        if (stream.Position != end)
            throw Malformed(stream);
        if (key == "location" && value is { Length: > 0 })
            locations.Add(value);
    }

    private static string ReadText(Stream stream, int length)
    {
        var bytes = new byte[length];
        stream.ReadExactly(bytes);
        return Encoding.UTF8.GetString(bytes);
    }

    private static void Skip(Stream stream, long count, long end)
    {
        if (count > end - stream.Position)
            throw Malformed(stream);
        stream.Seek(count, SeekOrigin.Current);
    }

    private static ulong ReadVarint(Stream stream)
    {
        ulong value = 0;
        for (var shift = 0; shift < 64; shift += 7)
        {
            var next = stream.ReadByte();
            if (next < 0)
                break;
            value |= (ulong)(next & 0x7F) << shift;
            if ((next & 0x80) == 0)
                return value;
        }

        throw Malformed(stream);
    }

    private static InvalidDataException Malformed(Stream stream) =>
        new($"Not a readable ONNX model: malformed at byte {stream.Position}.");
}
