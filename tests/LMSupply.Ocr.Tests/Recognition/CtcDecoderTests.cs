using AwesomeAssertions;
using LMSupply.Ocr.Recognition;

namespace LMSupply.Ocr.Tests.Recognition;

public class CtcDecoderTests : IDisposable
{
    private readonly string _tempDir;

    public CtcDecoderTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "lm-supply-ocr-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, recursive: true);
        GC.SuppressFinalize(this);
    }

    private CharacterDictionary CreateDict(params string[] characters)
    {
        var path = Path.Combine(_tempDir, $"dict-{Guid.NewGuid():N}.txt");
        File.WriteAllLines(path, characters);
        return new CharacterDictionary(path, useSpace: false);
    }

    // --- GreedyDecode 2D ---

    [Fact]
    public void GreedyDecode_2D_SingleTimestep_ReturnsCharacter()
    {
        var dict = CreateDict("a", "b", "c");
        // blank=0, a=1, b=2, c=3

        // 1 timestep, 4 vocab: highest logit at index 2 (b)
        var logits = new float[1, 4];
        logits[0, 0] = -1f; // blank
        logits[0, 1] = 0f;  // a
        logits[0, 2] = 5f;  // b (highest)
        logits[0, 3] = 1f;  // c

        var (text, confidence) = CtcDecoder.GreedyDecode(logits, dict);

        text.Should().Be("b");
        confidence.Should().BeGreaterThan(0f);
    }

    [Fact]
    public void GreedyDecode_2D_MultipleTimesteps_DecodesCorrectly()
    {
        var dict = CreateDict("h", "i");
        // blank=0, h=1, i=2

        // 3 timesteps, 3 vocab: sequence h, blank, i -> "hi"
        var logits = new float[3, 3];
        // timestep 0: h is highest
        logits[0, 0] = -1f; logits[0, 1] = 5f; logits[0, 2] = 0f;
        // timestep 1: blank is highest
        logits[1, 0] = 5f; logits[1, 1] = 0f; logits[1, 2] = 0f;
        // timestep 2: i is highest
        logits[2, 0] = -1f; logits[2, 1] = 0f; logits[2, 2] = 5f;

        var (text, _) = CtcDecoder.GreedyDecode(logits, dict);

        text.Should().Be("hi");
    }

    [Fact]
    public void GreedyDecode_2D_DuplicateCharacters_Deduplicated()
    {
        var dict = CreateDict("a");
        // blank=0, a=1

        // 3 timesteps: a, a, a -> "a" (CTC dedup)
        var logits = new float[3, 2];
        logits[0, 0] = -5f; logits[0, 1] = 5f; // a
        logits[1, 0] = -5f; logits[1, 1] = 5f; // a (duplicate)
        logits[2, 0] = -5f; logits[2, 1] = 5f; // a (duplicate)

        var (text, _) = CtcDecoder.GreedyDecode(logits, dict);

        text.Should().Be("a");
    }

    [Fact]
    public void GreedyDecode_2D_AllBlanks_ReturnsEmptyText()
    {
        var dict = CreateDict("a", "b");
        // blank=0, a=1, b=2

        // 2 timesteps: all blanks
        var logits = new float[2, 3];
        logits[0, 0] = 10f; logits[0, 1] = -5f; logits[0, 2] = -5f;
        logits[1, 0] = 10f; logits[1, 1] = -5f; logits[1, 2] = -5f;

        var (text, confidence) = CtcDecoder.GreedyDecode(logits, dict);

        text.Should().BeEmpty();
        confidence.Should().Be(0f); // No valid scores
    }

    [Fact]
    public void GreedyDecode_2D_ConfidenceIsAverageOfNonBlankProbs()
    {
        var dict = CreateDict("a");
        // blank=0, a=1

        // 2 timesteps: a, blank -> only "a"'s probability is used
        var logits = new float[2, 2];
        logits[0, 0] = 0f; logits[0, 1] = 10f; // a with high logit
        logits[1, 0] = 10f; logits[1, 1] = 0f;  // blank

        var (_, confidence) = CtcDecoder.GreedyDecode(logits, dict);

        // softmax(10) / (softmax(0) + softmax(10)) ≈ 0.99995
        confidence.Should().BeGreaterThan(0.99f);
        confidence.Should().BeLessThanOrEqualTo(1f);
    }

    // --- Output that is already a probability distribution ---
    // The PaddleOCR recognizers end in a softmax: every timestep row is non-negative and sums to 1.
    // Applying softmax again flattens each score towards 1/vocabulary-size, which on the real
    // vocabularies (438 to 18,385 entries) reported ~0.01 for a perfect read.

    [Fact]
    public void GreedyDecode_ProbabilityRows_ConfidenceIsTheProbabilityItself()
    {
        var dict = CreateDict("a", "b");
        // blank=0, a=1, b=2

        var probs = new float[2, 3];
        probs[0, 0] = 0.05f; probs[0, 1] = 0.90f; probs[0, 2] = 0.05f; // a
        probs[1, 0] = 0.10f; probs[1, 1] = 0.10f; probs[1, 2] = 0.80f; // b

        var (text, confidence) = CtcDecoder.GreedyDecode(probs, dict);

        text.Should().Be("ab");
        confidence.Should().BeApproximately(0.85f, 1e-4f);
    }

    [Fact]
    public void GreedyDecode_ProbabilityRows_OverARealisticVocabulary_KeepTheirScale()
    {
        var chars = Enumerable.Range(0, 999).Select(i => char.ConvertFromUtf32(0x4E00 + i)).ToArray();
        var dict = CreateDict(chars);
        const int vocab = 1000;

        var probs = new float[1, vocab];
        var rest = 0.05f / (vocab - 1);
        for (var v = 0; v < vocab; v++)
            probs[0, v] = rest;
        probs[0, 7] = 0.95f;

        var (_, confidence) = CtcDecoder.GreedyDecode(probs, dict);

        confidence.Should().BeApproximately(0.95f, 1e-3f,
            "a 95% read must not be reported as ~0.3% because a second softmax spread it across the vocabulary");
    }

    // --- a space the blank outweighs ---
    // Rows are "character, gap, character"; the gap is a blank whose second class is the space.

    [Theory]
    [InlineData("은", "4", 0.12f, "은 4")]    // before a number
    [InlineData("5", "L", 0.12f, "5 L")]
    [InlineData("로", "부", 0.03f, "로부")]    // inside a word
    [InlineData("1", "2", 0.07f, "12")]
    [InlineData(".", "담", 0.03f, ". 담")]    // Korean has a space after a full stop
    [InlineData(".", "담", 0.01f, ".담")]
    [InlineData(".", "7", 0.05f, ".7")]      // a decimal number
    [InlineData(",", "2", 0.05f, ",2")]
    [InlineData(".", "c", 0.05f, ".c")]      // an address
    public void GreedyDecode_SpaceTheModelSawButDidNotRankFirst_IsKept(string before, string after, float space, string expected)
    {
        var dict = CreateDict(before, after, " ");
        // blank=0, before=1, after=2, space=3
        var probs = new float[5, 4];
        probs[0, 1] = 1f;
        probs[1, 0] = 1f;
        probs[2, 0] = 1f - space; probs[2, 3] = space;
        probs[3, 0] = 1f;
        probs[4, 2] = 1f;

        var (text, confidence) = CtcDecoder.GreedyDecode(probs, dict);

        text.Should().Be(expected);
        confidence.Should().BeApproximately(1f, 1e-4f, "a recovered space does not lower the score of the characters");
    }

    [Fact]
    public void GreedyDecode_SpaceAlreadyRead_IsNotDoubled()
    {
        var dict = CreateDict("a", "b", " ");
        var probs = new float[5, 4];
        probs[0, 1] = 1f;
        probs[1, 0] = 0.6f; probs[1, 3] = 0.4f;
        probs[2, 3] = 1f;
        probs[3, 0] = 0.6f; probs[3, 3] = 0.4f;
        probs[4, 2] = 1f;

        CtcDecoder.GreedyDecode(probs, dict).text.Should().Be("a b");
    }

    // --- a space after a comma inside a number ---
    // Two timesteps from digit to digit. The model gives "50,397" and "50, 397" the same probability of a space.

    [Theory]
    [InlineData("50,397", 2, 0.4f, "50,397")]
    [InlineData("50,397", 2, 0.6f, "50,397")]      // the model even ranked the space first
    [InlineData("50,397", 3, 0.4f, "50, 397")]     // two numbers: the digit stands further away
    [InlineData("50,397", 3, 0.6f, "50, 397")]
    [InlineData("50,397", 3, 0.05f, "50,397")]     // the distance alone is not a space
    [InlineData("4,396,000", 2, 0.4f, "4,396,000")]
    [InlineData("50,39", 2, 0.4f, "50, 39")]       // no thousands separator: two or four digits after it
    [InlineData("50,3971", 2, 0.4f, "50, 3971")]
    [InlineData("2026,397", 2, 0.4f, "2026, 397")] // or four before it
    public void GreedyDecode_SpaceAfterACommaBetweenDigits_NeedsTheDistanceInAThousandsGroup(
        string characters, int stepsAfterComma, float space, string expected)
    {
        var dict = CreateDict([.. "0123456789".Select(c => c.ToString()), ",", " "]);
        // blank=0, digits=1..10, comma=11, space=12
        var rows = new List<(int Class, float Space)>();
        foreach (var c in characters)
        {
            rows.Add((c == ',' ? 11 : c - '0' + 1, 0f));
            for (var i = 1; i < (c == ',' ? stepsAfterComma : 2); i++)
                rows.Add((0, c == ',' && i == 1 ? space : 0f));
        }

        var probs = new float[rows.Count, 13];
        for (var t = 0; t < rows.Count; t++)
        {
            probs[t, rows[t].Class] = 1f - rows[t].Space;
            probs[t, 12] = rows[t].Space;
        }

        CtcDecoder.GreedyDecode(probs, dict).text.Should().Be(expected);
    }

    [Fact]
    public void GreedyDecode_RawLogitsThatHappenToBeNonNegative_AreStillNormalized()
    {
        // Non-negative is not enough to be a distribution: these rows sum to 12, not 1.
        var dict = CreateDict("a");
        var logits = new float[1, 2];
        logits[0, 0] = 2f; logits[0, 1] = 10f;

        var (_, confidence) = CtcDecoder.GreedyDecode(logits, dict);

        confidence.Should().BeGreaterThan(0.99f).And.BeLessThanOrEqualTo(1f);
    }

    // --- GreedyDecode 3D ---

    [Fact]
    public void GreedyDecode_3D_ExtractsBatchZero()
    {
        var dict = CreateDict("x", "y");
        // blank=0, x=1, y=2

        // Batch=1, T=2, V=3
        var logits = new float[1, 2, 3];
        logits[0, 0, 0] = -1f; logits[0, 0, 1] = 5f; logits[0, 0, 2] = 0f; // x
        logits[0, 1, 0] = -1f; logits[0, 1, 1] = 0f; logits[0, 1, 2] = 5f; // y

        var (text, _) = CtcDecoder.GreedyDecode(logits, dict);

        text.Should().Be("xy");
    }

    [Fact]
    public void GreedyDecode_3D_ConsistentWith2D()
    {
        var dict2d = CreateDict("a", "b");
        var dict3d = CreateDict("a", "b");

        var logits2D = new float[2, 3];
        logits2D[0, 0] = 0f; logits2D[0, 1] = 5f; logits2D[0, 2] = 1f;
        logits2D[1, 0] = 0f; logits2D[1, 1] = 1f; logits2D[1, 2] = 5f;

        var logits3D = new float[1, 2, 3];
        logits3D[0, 0, 0] = 0f; logits3D[0, 0, 1] = 5f; logits3D[0, 0, 2] = 1f;
        logits3D[0, 1, 0] = 0f; logits3D[0, 1, 1] = 1f; logits3D[0, 1, 2] = 5f;

        var result2D = CtcDecoder.GreedyDecode(logits2D, dict2d);
        var result3D = CtcDecoder.GreedyDecode(logits3D, dict3d);

        result2D.text.Should().Be(result3D.text);
        result2D.confidence.Should().BeApproximately(result3D.confidence, 1e-6f);
    }

    // --- Softmax numerical stability ---

    [Fact]
    public void GreedyDecode_2D_LargeLogits_DoesNotOverflow()
    {
        var dict = CreateDict("a");
        // blank=0, a=1

        var logits = new float[1, 2];
        logits[0, 0] = -1000f;
        logits[0, 1] = 1000f; // Very large logit

        var (text, confidence) = CtcDecoder.GreedyDecode(logits, dict);

        text.Should().Be("a");
        confidence.Should().BeGreaterThan(0f);
        float.IsNaN(confidence).Should().BeFalse();
        float.IsInfinity(confidence).Should().BeFalse();
    }

    [Fact]
    public void GreedyDecode_2D_NegativeLogits_WorksCorrectly()
    {
        var dict = CreateDict("a", "b");
        // blank=0, a=1, b=2

        // All negative logits; b is "least negative"
        var logits = new float[1, 3];
        logits[0, 0] = -10f;
        logits[0, 1] = -5f;
        logits[0, 2] = -2f; // b is highest

        var (text, _) = CtcDecoder.GreedyDecode(logits, dict);

        text.Should().Be("b");
    }
}
