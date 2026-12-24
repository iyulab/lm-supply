using System.Text.Json;
using LMSupply.Llama.Server;
using Xunit;

namespace LMSupply.Llama.Tests.Server;

/// <summary>The <c>content</c> of a message on the wire: a string, or typed parts when the message has an image.</summary>
public class ChatRequestImageTests
{
    private static JsonElement Content(ChatCompletionMessage message) =>
        JsonElement.Parse(JsonSerializer.Serialize(message, LlamaServerClient.JsonOptions)).GetProperty("content");

    [Fact]
    public void ATextMessage_IsAString() =>
        Assert.Equal("hello", Content(ChatCompletionMessage.User("hello")).GetString());

    [Fact]
    public void AMessageWithAnImage_IsItsPartsInOrder()
    {
        var content = Content(new ChatCompletionMessage
        {
            Role = "user",
            Content = "the text alone",
            Parts = [ChatCompletionContentPart.OfText("What is this?"), ChatCompletionContentPart.OfImage("data:image/png;base64,AAAA")],
        });

        Assert.Equal(2, content.GetArrayLength());
        Assert.Equal("text", content[0].GetProperty("type").GetString());
        Assert.Equal("What is this?", content[0].GetProperty("text").GetString());
        Assert.Equal("image_url", content[1].GetProperty("type").GetString());
        Assert.Equal("data:image/png;base64,AAAA", content[1].GetProperty("image_url").GetProperty("url").GetString());
    }
}
