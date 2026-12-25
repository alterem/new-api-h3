package codex

import (
	"encoding/json"
	"testing"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/constant"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	relayconstant "github.com/QuantumNous/new-api/relay/constant"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert"
	"github.com/samber/lo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGetRequestURLAlphaSearch(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{
			ChannelType:    constant.ChannelTypeCodex,
			ChannelBaseUrl: "https://chatgpt.com",
		},
		RelayMode: relayconstant.RelayModeAlphaSearch,
	}

	url, err := adaptor.GetRequestURL(info)
	require.NoError(t, err)
	assert.Equal(t, "https://chatgpt.com/backend-api/codex/alpha/search", url)
}

// The Codex backend rejects these fields, so the adaptor clears them rather
// than forwarding what the client sent.
func TestConvertOpenAIResponsesRequestDropsPenalties(t *testing.T) {
	adaptor := &Adaptor{}
	info := &relaycommon.RelayInfo{
		ChannelMeta: &relaycommon.ChannelMeta{ChannelType: constant.ChannelTypeCodex},
		RelayMode:   relayconstant.RelayModeResponses,
	}

	converted, err := adaptor.ConvertOpenAIResponsesRequest(nil, info, dto.OpenAIResponsesRequest{
		Model:            "gpt-5-codex",
		Input:            json.RawMessage(`"hello"`),
		MaxOutputTokens:  lo.ToPtr(uint(128)),
		Temperature:      lo.ToPtr(1.0),
		FrequencyPenalty: json.RawMessage(`1.5`),
		PresencePenalty:  json.RawMessage(`1.5`),
	})
	require.NoError(t, err)

	request, ok := converted.(dto.OpenAIResponsesRequest)
	require.True(t, ok)
	assert.Equal(t, lo.ToPtr(uint(128)), request.MaxOutputTokens)
	assert.Nil(t, request.Temperature)
	assert.Nil(t, request.FrequencyPenalty)
	assert.Nil(t, request.PresencePenalty)
}

func TestConvertOpenAIResponsesRequestPreservesOutputLimit(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		chat bool
		want string
	}{
		{name: "responses", body: `{"max_output_tokens":50}`, want: `50`},
		{name: "responses omitted", body: `{}`},
		{name: "responses explicit zero", body: `{"max_output_tokens":0}`, want: `0`},
		{name: "chat max_tokens", body: `{"max_tokens":64}`, chat: true, want: `64`},
		{name: "chat max_completion_tokens", body: `{"max_completion_tokens":64}`, chat: true, want: `64`},
		{name: "chat completion limit takes precedence", body: `{"max_tokens":128,"max_completion_tokens":64}`, chat: true, want: `64`},
		{name: "chat omitted", body: `{}`, chat: true},
		{name: "chat explicit zero", body: `{"max_completion_tokens":0}`, chat: true, want: `0`},
	} {
		for _, stream := range []bool{false, true} {
			name := tc.name + "/non-stream"
			if stream {
				name = tc.name + "/stream"
			}
			t.Run(name, func(t *testing.T) {
				var request dto.OpenAIResponsesRequest
				if tc.chat {
					var chat dto.GeneralOpenAIRequest
					require.NoError(t, common.UnmarshalJsonStr(tc.body, &chat))
					chat.Model = "gpt-5-codex"
					chat.Stream = lo.ToPtr(stream)
					converted, err := relayconvert.ChatCompletionsRequestToResponsesRequest(&chat)
					require.NoError(t, err)
					require.NotNil(t, converted)
					request = *converted
				} else {
					require.NoError(t, common.UnmarshalJsonStr(tc.body, &request))
					request.Model = "gpt-5-codex"
					request.Stream = lo.ToPtr(stream)
				}
				info := &relaycommon.RelayInfo{
					ChannelMeta: &relaycommon.ChannelMeta{ChannelType: constant.ChannelTypeCodex},
					RelayMode:   relayconstant.RelayModeResponses,
					IsStream:    stream,
				}
				converted, err := (&Adaptor{}).ConvertOpenAIResponsesRequest(nil, info, request)
				require.NoError(t, err)
				body, err := common.Marshal(converted)
				require.NoError(t, err)
				var fields map[string]json.RawMessage
				require.NoError(t, common.Unmarshal(body, &fields))
				assert.Equal(t, tc.want, string(fields["max_output_tokens"]))
				assert.Equal(t, "false", string(fields["store"]))
				assert.Equal(t, stream, string(fields["stream"]) == "true")
			})
		}
	}
}
