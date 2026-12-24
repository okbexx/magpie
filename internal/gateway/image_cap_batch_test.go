package gateway

import (
	"fmt"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// shotsResponses builds a Responses request whose images live inside
// function_call_output items (Codex's view_image), matching the shape
// where an agent inspects N+1 screenshots against an N-image cap.
func shotsResponses(n int) string {
	var b strings.Builder
	b.WriteString(`{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"inspect screenshots"}]}`)
	for i := range n {
		fmt.Fprintf(&b, `,{"type":"function_call_output","call_id":"call_%02d","output":[{"type":"input_text","text":"shot %d"},{"type":"input_image","image_url":%q}]}`, i, i, capShot(i))
	}
	b.WriteString(`]}`)
	return b.String()
}

// The omission placeholder must tell the model the exact image-count cap,
// clarify that the cap is by count rather than image size, warn that
// re-opening omitted images evicts other images, and name neither magpie
// nor any vendor.
func TestImageOverCapTextNamesCapAndWarnsAgainstReopening(t *testing.T) {
	got := imageOverCapText(8)
	for _, want := range []string{"8 images", "by count", "not image size", "Re-opening omitted images will evict other images"} {
		if !strings.Contains(got, want) {
			t.Errorf("placeholder %q missing %q", got, want)
		}
	}
	lower := strings.ToLower(got)
	for _, forbid := range []string{"magpie", "openai", "copilot", "anthropic", "100milionseek", "coarena"} {
		if strings.Contains(lower, forbid) {
			t.Errorf("placeholder %q must not name %q", got, forbid)
		}
	}
}

// When a conversation grows past an image cap one screenshot per turn,
// evicting in batches of max(1, most/4) keeps the serialized prefix
// byte-for-byte identical across consecutive turns within each batch so
// upstream prompt caching stays hot instead of missing on every turn.
func TestImageCapBatchEvictionKeepsPrefixStable(t *testing.T) {
	t.Run("responses_cap_8", func(t *testing.T) {
		const most = 8
		// 8 images: untouched
		b8 := shotsResponses(8)
		out8, left8, ok8 := withoutImagesOver(provider.Responses, []byte(b8), most)
		if !ok8 || left8 != 0 || string(out8) != b8 {
			t.Fatalf("8 images: ok=%v left=%d changed=%v", ok8, left8, string(out8) != b8)
		}

		// 9 images (rawOver=1 -> batch over=2): omits 0, 1; keeps 2..8 (7 images)
		out9, left9, ok9 := withoutImagesOver(provider.Responses, []byte(shotsResponses(9)), most)
		if !ok9 || left9 != 2 {
			t.Fatalf("9 images: ok=%v left=%d, want true, 2", ok9, left9)
		}
		if n := strings.Count(string(out9), `"type":"input_image"`); n != 7 {
			t.Fatalf("9 images kept %d images, want 7", n)
		}

		// 10 images (rawOver=2 -> batch over=2): still omits only 0, 1; keeps 2..9 (8 images)
		out10, left10, ok10 := withoutImagesOver(provider.Responses, []byte(shotsResponses(10)), most)
		if !ok10 || left10 != 2 {
			t.Fatalf("10 images: ok=%v left=%d, want true, 2", ok10, left10)
		}
		if n := strings.Count(string(out10), `"type":"input_image"`); n != 8 {
			t.Fatalf("10 images kept %d images, want 8", n)
		}

		// The entire prefix through turn 9's output item must be byte-for-byte
		// identical between turn 9 and turn 10.
		prefix9 := strings.TrimSuffix(string(out9), `]}`)
		if !strings.HasPrefix(string(out10), prefix9+",") {
			t.Fatalf("turn 10 rewrote turn 9's prefix:\nturn9:  %s\nturn10: %s", prefix9, string(out10))
		}

		// 11 images (rawOver=3 -> batch over=4) and 12 images (rawOver=4 -> batch over=4)
		// again share an identical prefix.
		out11, left11, ok11 := withoutImagesOver(provider.Responses, []byte(shotsResponses(11)), most)
		out12, left12, ok12 := withoutImagesOver(provider.Responses, []byte(shotsResponses(12)), most)
		if !ok11 || left11 != 4 || !ok12 || left12 != 4 {
			t.Fatalf("11/12 images: (%v,%d) (%v,%d), want (true,4) (true,4)", ok11, left11, ok12, left12)
		}
		prefix11 := strings.TrimSuffix(string(out11), `]}`)
		if !strings.HasPrefix(string(out12), prefix11+",") {
			t.Fatalf("turn 12 rewrote turn 11's prefix")
		}
	})

	t.Run("chat_cap_12_step_3", func(t *testing.T) {
		const most = 12
		// 13, 14, 15 images (rawOver = 1, 2, 3) all round to over = 3,
		// so all three turns omit the exact same oldest 3 images (0, 1, 2).
		for _, total := range []int{13, 14, 15} {
			body := shotsChat("m", rangeSlice(total-1), []int{99})
			out, left, ok := withoutImagesOver(provider.Chat, []byte(body), most)
			if !ok || left != 3 {
				t.Fatalf("total=%d: ok=%v left=%d, want true, 3", total, ok, left)
			}
			for _, gone := range []int{0, 1, 2} {
				if strings.Contains(string(out), shot(gone)) {
					t.Errorf("total=%d: %s was not omitted", total, shot(gone))
				}
			}
			if !strings.Contains(string(out), shot(3)) {
				t.Errorf("total=%d: %s was omitted unexpectedly", total, shot(3))
			}
		}
	})
}

// Small caps (most < 8) keep step = 1 so they never over-evict, and batch
// rounding clamps cleanly to len(hist) when the latest user message carries
// most of the cap by itself.
func TestImageCapBatchEvictionClampsToHistoryAndSmallCaps(t *testing.T) {
	// Small cap (most = 4 -> step = 1): 5 images omits exactly 1.
	body := shotsChat("m", []int{0, 1, 2, 3}, []int{90})
	out, left, ok := withoutImagesOver(provider.Chat, []byte(body), 4)
	if !ok || left != 1 || strings.Contains(string(out), shot(0)) || !strings.Contains(string(out), shot(1)) {
		t.Fatalf("cap 4: ok=%v left=%d", ok, left)
	}

	// Latest message holds all 8 slots, history holds 1: rawOver=1, step=2
	// clamps to len(hist)=1 without panic and preserves all 8 latest images.
	body = shotsChat("m", []int{0}, []int{90, 91, 92, 93, 94, 95, 96, 97})
	out, left, ok = withoutImagesOver(provider.Chat, []byte(body), 8)
	if !ok || left != 1 {
		t.Fatalf("clamp to hist: ok=%v left=%d, want true, 1", ok, left)
	}
	if strings.Contains(string(out), shot(0)) || strings.Count(string(out), `"type":"image_url"`) != 8 {
		t.Fatalf("clamp to hist: wrong images kept in %s", string(out))
	}
}

func rangeSlice(n int) []int {
	s := make([]int, n)
	for i := range n {
		s[i] = i
	}
	return s
}
