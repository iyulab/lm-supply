using LMSupply.Decider.Internal;

namespace LMSupply.Decider;

/// <summary>
/// A decision whose right answer is known: what <see cref="DecisionCalibration"/> measures and fits on.
/// </summary>
public sealed class LabelledDecision
{
    /// <summary>
    /// Creates a labelled decision from probabilities you kept.
    /// </summary>
    /// <param name="kind">The kind of the question.</param>
    /// <param name="probabilities">
    /// The probability of each answer as the model gave it, without a temperature; for a choice that allows «none of these», that
    /// probability too. Scaled to sum to 1.
    /// </param>
    /// <param name="rightAnswer">The index in <paramref name="probabilities"/> of the right answer.</param>
    public LabelledDecision(DecisionKind kind, IReadOnlyList<double> probabilities, int rightAnswer)
    {
        ArgumentNullException.ThrowIfNull(probabilities);
        if (probabilities.Count < 2)
            throw new ArgumentException("A decision has at least two answers.", nameof(probabilities));
        if (probabilities.Any(p => !(p >= 0) || double.IsInfinity(p)) || probabilities.Sum() <= 0)
            throw new ArgumentException("Probabilities must be 0 or more, and at least one above 0.", nameof(probabilities));
        ArgumentOutOfRangeException.ThrowIfNegative(rightAnswer);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(rightAnswer, probabilities.Count);

        Kind = kind;
        Probabilities = DecisionMath.Normalize(probabilities);
        RightAnswer = rightAnswer;
    }

    /// <summary>The kind of the question.</summary>
    public DecisionKind Kind { get; }

    /// <summary>The probability of each answer; they sum to 1.</summary>
    public IReadOnlyList<double> Probabilities { get; }

    /// <summary>The index in <see cref="Probabilities"/> of the right answer.</summary>
    public int RightAnswer { get; }

    /// <summary>A choice with its right option; <see langword="null"/> when none of the options is right.</summary>
    public static LabelledDecision Choice(Decision decision, string? rightOption)
    {
        Check(decision, DecisionKind.Choice);
        var options = decision.Probabilities.Keys.ToList();
        var index = rightOption is null ? options.Count : options.IndexOf(rightOption);
        if (index < 0)
            throw new ArgumentException($"'{rightOption}' is not an option of this decision: {string.Join(", ", options)}.", nameof(rightOption));

        // Without a right option, the slot is there even when the question did not offer «none of these»: the model was wrong.
        return new LabelledDecision(
            DecisionKind.Choice,
            decision.NoneProbability > 0 || rightOption is null
                ? [.. decision.Probabilities.Values, decision.NoneProbability]
                : [.. decision.Probabilities.Values],
            index);
    }

    /// <summary>A yes/no decision with its right answer.</summary>
    public static LabelledDecision YesNo(Decision decision, bool rightAnswer)
    {
        Check(decision, DecisionKind.YesNo);
        return new LabelledDecision(DecisionKind.YesNo, [decision.Probability, 1 - decision.Probability], rightAnswer ? 0 : 1);
    }

    /// <summary>A score with its right level, 0 being the first.</summary>
    public static LabelledDecision Score(Decision decision, int rightLevel)
    {
        Check(decision, DecisionKind.Score);
        return new LabelledDecision(DecisionKind.Score, [.. decision.Probabilities.Values], rightLevel);
    }

    private static void Check(Decision decision, DecisionKind kind)
    {
        ArgumentNullException.ThrowIfNull(decision);
        if (decision.Kind != kind)
            throw new ArgumentException($"This decision answers a {decision.Kind} question, not a {kind} question.", nameof(decision));
        if (decision.Calibrated)
            throw new ArgumentException(
                "A temperature was already applied to this decision. Label decisions of a model loaded without DeciderOptions.Temperature.",
                nameof(decision));
    }
}

/// <summary>
/// How well stated confidence matches how often the answers are right.
/// </summary>
/// <param name="Count">The number of decisions.</param>
/// <param name="Accuracy">The share whose most probable answer is the right one.</param>
/// <param name="MeanConfidence">The mean probability of the most probable answer. Above <paramref name="Accuracy"/>, the model claims more than it delivers.</param>
/// <param name="CalibrationError">
/// The expected calibration error: over ten equal bands of confidence, the gap between mean confidence and accuracy, weighted by
/// how many decisions fall in the band. 0.05 is five percentage points.
/// </param>
public sealed record CalibrationReport(int Count, double Accuracy, double MeanConfidence, double CalibrationError);

/// <summary>
/// A fitted temperature and what it does to the decisions it was fitted on.
/// </summary>
/// <param name="Temperature">The value for <see cref="DeciderOptions.Temperature"/>.</param>
/// <param name="Before">The decisions as the model gave them.</param>
/// <param name="After">The same decisions with the temperature applied.</param>
public sealed record TemperatureFit(double Temperature, CalibrationReport Before, CalibrationReport After);

/// <summary>
/// Measures how far a model's stated probabilities can be taken at their word on your data, and fits the temperature that
/// brings them closer.
/// </summary>
public static class DecisionCalibration
{
    private const int Bands = 10;
    private const double MinTemperature = 0.05, MaxTemperature = 20;

    /// <summary>
    /// The calibration of <paramref name="decisions"/>, with <paramref name="temperature"/> applied first. Use decisions that
    /// the temperature was not fitted on.
    /// </summary>
    /// <param name="decisions">Decisions with their right answers.</param>
    /// <param name="temperature">The temperature to apply; 1 leaves the probabilities as they are.</param>
    public static CalibrationReport Measure(IEnumerable<LabelledDecision> decisions, double temperature = 1)
    {
        ArgumentNullException.ThrowIfNull(decisions);
        if (!(temperature > 0) || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "The temperature must be a positive number.");

        var list = decisions.ToList();
        if (list.Count == 0)
            throw new ArgumentException("There are no decisions to measure.", nameof(decisions));

        return Report(list, temperature);
    }

    /// <summary>
    /// The temperature for each kind of question in <paramref name="decisions"/>: the one under which the confidence best
    /// predicts whether the answer is right (maximum likelihood). A temperature never changes which answer comes first.
    /// </summary>
    /// <param name="decisions">Decisions of one model with their right answers; a few hundred of a kind is a good number.</param>
    /// <returns>A fit per kind. Put the temperatures in <see cref="DeciderOptions.Temperature"/> and load the model again.</returns>
    /// <exception cref="ArgumentException">
    /// There are no decisions, or those of one kind are all right or all wrong, which fits no temperature.
    /// </exception>
    public static IReadOnlyDictionary<DecisionKind, TemperatureFit> FitTemperature(IEnumerable<LabelledDecision> decisions)
    {
        ArgumentNullException.ThrowIfNull(decisions);
        var kinds = decisions.GroupBy(d => d.Kind).ToList();
        if (kinds.Count == 0)
            throw new ArgumentException("There are no decisions to fit on.", nameof(decisions));

        var fits = new Dictionary<DecisionKind, TemperatureFit>();
        foreach (var kind in kinds)
        {
            var list = kind.ToList();
            var right = list.Count(d => TopAnswer(d.Probabilities) == d.RightAnswer);
            if (right == 0 || right == list.Count)
                throw new ArgumentException(
                    $"The {list.Count} {kind.Key} decisions are all {(right == 0 ? "wrong" : "right")}; a temperature needs both right and wrong answers.",
                    nameof(decisions));

            var temperature = Fit(list);
            fits[kind.Key] = new TemperatureFit(temperature, Report(list, 1), Report(list, temperature));
        }

        return fits;
    }

    // The likelihood over ln T can have more than one dip, so the whole range is walked before the best step is refined.
    private static double Fit(List<LabelledDecision> decisions)
    {
        double low = Math.Log(MinTemperature), high = Math.Log(MaxTemperature);
        foreach (var steps in (int[])[120, 20, 20])
        {
            var step = (high - low) / steps;
            var best = Enumerable.Range(0, steps + 1).Select(i => low + i * step).MinBy(t => Loss(decisions, Math.Exp(t)));
            (low, high) = (Math.Max(best - step, Math.Log(MinTemperature)), Math.Min(best + step, Math.Log(MaxTemperature)));
        }

        return Math.Round(Math.Exp((low + high) / 2), 3);
    }

    private static double Loss(List<LabelledDecision> decisions, double temperature)
    {
        var loss = 0.0;
        foreach (var d in decisions)
        {
            var confidence = DecisionMath.ApplyTemperature(d.Probabilities, temperature).Max();
            var likelihood = TopAnswer(d.Probabilities) == d.RightAnswer ? confidence : 1 - confidence;
            loss -= Math.Log(Math.Max(likelihood, 1e-12));
        }

        return loss;
    }

    private static CalibrationReport Report(List<LabelledDecision> decisions, double temperature)
    {
        var count = new int[Bands];
        var right = new int[Bands];
        var confidence = new double[Bands];
        foreach (var d in decisions)
        {
            var stated = DecisionMath.ApplyTemperature(d.Probabilities, temperature).Max();
            var band = Math.Min((int)(stated * Bands), Bands - 1);
            count[band]++;
            confidence[band] += stated;
            if (TopAnswer(d.Probabilities) == d.RightAnswer)
                right[band]++;
        }

        var error = Enumerable.Range(0, Bands).Sum(b => Math.Abs(confidence[b] - right[b])) / decisions.Count;
        return new CalibrationReport(decisions.Count, (double)right.Sum() / decisions.Count, confidence.Sum() / decisions.Count, error);
    }

    private static int TopAnswer(IReadOnlyList<double> probabilities)
    {
        var best = 0;
        for (var i = 1; i < probabilities.Count; i++)
            if (probabilities[i] > probabilities[best])
                best = i;
        return best;
    }
}
