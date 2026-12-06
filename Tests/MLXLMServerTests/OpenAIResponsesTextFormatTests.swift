import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

@Suite("Responses text.format reaches the Chat response_format")
struct OpenAIResponsesTextFormatTests {
    static func decode(_ json: String) throws -> OpenAIResponseRequest {
        try JSONDecoder().decode(OpenAIResponseRequest.self, from: Data(json.utf8))
    }

    @Test func jsonSchemaIsFlattenedIntoTheFormat() throws {
        let request = try Self.decode(
            #"{"model":"m","input":"hi","text":{"format":{"type":"json_schema","name":"city","strict":true,"#
                + #""schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}}"#
        )
        let format = try #require(
            request.chatCompletionRequest(honoringTextFormat: true).responseFormat)
        #expect(format.type == .jsonSchema)
        #expect(format.jsonSchema?.name == "city" && format.jsonSchema?.strict == true)
        #expect(
            format.jsonSchema?.schema
                == .object([
                    "type": .string("object"),
                    "properties": .object(["city": .object(["type": .string("string")])]),
                    "required": .array([.string("city")]),
                ]))
        #expect(format.requiresJSONOutput)
    }

    @Test func jsonObjectAndTextAndAbsence() throws {
        let object = try Self.decode(
            #"{"model":"m","input":"hi","text":{"format":{"type":"json_object"}}}"#)
        #expect(
            object.chatCompletionRequest(honoringTextFormat: true).responseFormat == .jsonObject())
        let text = try Self.decode(#"{"model":"m","input":"hi","text":{"format":{"type":"text"}}}"#)
        #expect(text.chatCompletionRequest(honoringTextFormat: true).responseFormat == .text())
        let none = try Self.decode(#"{"model":"m","input":"hi"}"#)
        #expect(
            none.text == nil
                && none.chatCompletionRequest(honoringTextFormat: true).responseFormat == nil)
    }

    @Test func killSwitchIgnoresTheFormatAsBefore() throws {
        let request = try Self.decode(
            #"{"model":"m","input":"hi","text":{"format":{"type":"json_object"}}}"#)
        #expect(request.chatCompletionRequest(honoringTextFormat: false).responseFormat == nil)
    }

    @Test func aSchemaFormatWithoutASchemaIsRefused() {
        #expect(throws: DecodingError.self) {
            try Self.decode(
                #"{"model":"m","input":"hi","text":{"format":{"type":"json_schema","name":"x"}}}"#)
        }
    }
}
