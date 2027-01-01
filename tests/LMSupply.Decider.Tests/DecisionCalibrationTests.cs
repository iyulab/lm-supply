using LMSupply.Decider.Internal;

namespace LMSupply.Decider.Tests;

public class DecisionCalibrationTests
{
    /// <summary>Decisions whose answers are right as often as the probabilities say, then sharpened as an overconfident model would.</summary>
    private static List<LabelledDecision> Overconfident(double sharpness, int count, DecisionKind kind = DecisionKind.Choice, int answers = 5, int seed = 7)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, count).Select(_ =>
        {
            var honest = DecisionMath.Normalize(Enumerable.Range(0, answers).Select(_ => Math.Exp(3 * random.NextDouble())).ToArray());
            var draw = random.NextDouble();
            var right = 0;
            while (right < answers - 1 && (draw -= honest[right]) > 0)
                right++;
            return new LabelledDecision(kind, DecisionMath.ApplyTemperature(honest, 1 / sharpness), right);
        }).ToList();
    }

    [Theory]
    [InlineData(3.0)]
    [InlineData(1.0)]
    [InlineData(0.5)]
    public void TheFittedTemperature_UndoesTheSharpening(double sharpness)
    {
        var fit = DecisionCalibration.FitTemperature(Overconfident(sharpness, 4000))[DecisionKind.Choice];

        Assert.InRange(fit.Temperature, sharpness * 0.85, sharpness * 1.15);
        Assert.True(fit.After.CalibrationError < 0.04, $"error after {fit.After.CalibrationError:F3}");
        Assert.Equal(fit.Before.Accuracy, fit.After.Accuracy);
    }

    [Fact]
    public void ATemperatureFittedOnSomeDecisions_HelpsOnOthers()
    {
        var fit = DecisionCalibration.FitTemperature(Overconfident(3, 300, seed: 1))[DecisionKind.Choice];
        var others = Overconfident(3, 3000, seed: 2);

        var before = DecisionCalibration.Measure(others);
        var after = DecisionCalibration.Measure(others, fit.Temperature);

        Assert.True(before.MeanConfidence > before.Accuracy + 0.1);
        Assert.True(after.CalibrationError < before.CalibrationError / 2, $"{before.CalibrationError:F3} -> {after.CalibrationError:F3}");
    }

    [Fact]
    public void EachKind_GetsItsOwnTemperature()
    {
        var fits = DecisionCalibration.FitTemperature(
            [.. Overconfident(3, 3000), .. Overconfident(1, 3000, DecisionKind.YesNo, answers: 2)]);

        Assert.Equal(2, fits.Count);
        Assert.InRange(fits[DecisionKind.Choice].Temperature, 2.5, 3.5);
        Assert.InRange(fits[DecisionKind.YesNo].Temperature, 0.8, 1.25);
    }

    [Fact]
    public void TheError_IsTheWeightedGapOverTenBands()
    {
        // Band 0.9-1.0: two at 0.95, one right -> gap 0.45 * 2; band 0.6-0.7: one at 0.6, right -> gap 0.4.
        var report = DecisionCalibration.Measure(
        [
            new(DecisionKind.YesNo, [0.95, 0.05], 0),
            new(DecisionKind.YesNo, [0.05, 0.95], 0),
            new(DecisionKind.YesNo, [0.6, 0.4], 0),
        ]);

        Assert.Equal(3, report.Count);
        Assert.Equal(2 / 3.0, report.Accuracy, 9);
        Assert.Equal(2.5 / 3, report.MeanConfidence, 9);
        Assert.Equal((0.9 + 0.4) / 3, report.CalibrationError, 9);
    }

    [Theory]
    [InlineData(0, "right")]
    [InlineData(1, "wrong")]
    public void DecisionsAllRightOrAllWrong_FitNothing(int rightAnswer, string said)
    {
        var all = Enumerable.Repeat(new LabelledDecision(DecisionKind.YesNo, [0.9, 0.1], rightAnswer), 5);

        var ex = Assert.Throws<ArgumentException>(() => DecisionCalibration.FitTemperature(all));

        Assert.Contains($"all {said}", ex.Message);
    }

    [Fact]
    public void ACertainAndWrongDecision_StillFits()
    {
        var fit = DecisionCalibration.FitTemperature(
            [new(DecisionKind.Choice, [1, 0, 0], 2), .. Overconfident(3, 2000)])[DecisionKind.Choice];

        Assert.InRange(fit.Temperature, 2.5, 3.6);
    }

    private static Decision Decide(DecisionQuestion question, double[] p, double? temperature = null) =>
        DecisionMath.Build(question, p, DecisionPath.Emulated, 1,
            temperature is { } t ? new Dictionary<DecisionKind, double> { [question.Kind] = t } : null);

    [Fact]
    public void ADecision_IsLabelledByItsOwnAnswer()
    {
        var choice = Decide(DecisionQuestion.Choice("team?", ["a", "b"], allowNone: true), [0.2, 0.5, 0.3]);
        Assert.Equal(1, LabelledDecision.Choice(choice, "b").RightAnswer);
        Assert.Equal(2, LabelledDecision.Choice(choice, null).RightAnswer);
        Assert.Equal([0.2, 0.5, 0.3], LabelledDecision.Choice(choice, "b").Probabilities);
        Assert.Throws<ArgumentException>(() => LabelledDecision.Choice(choice, "c"));

        // «None» was not offered, and none of the options is right: the decision is wrong whatever it says.
        var closed = Decide(DecisionQuestion.Choice("team?", ["a", "b"]), [0.4, 0.6]);
        Assert.Equal(0, DecisionCalibration.Measure([LabelledDecision.Choice(closed, null)]).Accuracy);

        var yesNo = Decide(DecisionQuestion.YesNo("ok?"), [0.3, 0.7]);
        Assert.Equal(1, DecisionCalibration.Measure([LabelledDecision.YesNo(yesNo, false)]).Accuracy);

        var score = Decide(DecisionQuestion.Score("how?", ["low", "mid", "high"]), [0.1, 0.2, 0.7]);
        Assert.Equal(1, DecisionCalibration.Measure([LabelledDecision.Score(score, 2)]).Accuracy);
        Assert.Throws<ArgumentOutOfRangeException>(() => LabelledDecision.Score(score, 3));
        Assert.Throws<ArgumentException>(() => LabelledDecision.YesNo(score, true));
    }

    [Fact]
    public void ADecisionThatAlreadyHasATemperature_IsRefused()
    {
        var decision = Decide(DecisionQuestion.YesNo("ok?"), [0.3, 0.7], temperature: 2);

        Assert.Contains("already applied", Assert.Throws<ArgumentException>(() => LabelledDecision.YesNo(decision, true)).Message);
    }

    [Fact]
    public void ProbabilitiesThatCannotBe_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => new LabelledDecision(DecisionKind.YesNo, [0, 0], 0));
        Assert.Throws<ArgumentException>(() => new LabelledDecision(DecisionKind.YesNo, [double.NaN, 1], 0));
        Assert.Throws<ArgumentException>(() => new LabelledDecision(DecisionKind.YesNo, [1], 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LabelledDecision(DecisionKind.YesNo, [1, 0], 2));
        Assert.Throws<ArgumentException>(() => DecisionCalibration.Measure([]));
        Assert.Throws<ArgumentException>(() => DecisionCalibration.FitTemperature([]));
    }
}
