package embed

import "strings"

// splitText cuts text into chunks of at most maxTokens tokens, with about
// overlapTokens of shared text between neighbours. count reports a string's
// token count (the model's tokenizer in production, a word count in tests).
// Cuts prefer a paragraph, then a word boundary near the budget; binary search
// keeps the repeated token counting logarithmic instead of quadratic.
func splitText(text string, maxTokens, overlapTokens int, count func(string) int) []string {
	if text == "" {
		return nil
	}
	if maxTokens <= 0 {
		return []string{text}
	}
	var chunks []string
	remaining := text
	for remaining != "" {
		if count(remaining) <= maxTokens {
			chunks = append(chunks, remaining)
			break
		}
		// Longest prefix that fits: count grows with the prefix, so search.
		lo, hi := 1, len(remaining)-1
		for lo < hi {
			mid := lo + (hi-lo+1)/2
			if count(remaining[:mid]) <= maxTokens {
				lo = mid
			} else {
				hi = mid - 1
			}
		}
		cut := lo
		// Snap to a boundary in the second half so chunks rarely end mid-word.
		if idx := strings.LastIndexByte(remaining[:cut], '\n'); idx >= cut/2 {
			cut = idx + 1
		} else if idx := strings.LastIndexAny(remaining[:cut], " \t"); idx >= cut/2 {
			cut = idx + 1
		}
		chunks = append(chunks, remaining[:cut])

		// Advance to the smallest start whose tail fits the overlap budget.
		lo, hi = 0, cut
		for lo < hi {
			mid := (lo + hi) / 2
			if count(remaining[mid:cut]) <= overlapTokens {
				hi = mid
			} else {
				lo = mid + 1
			}
		}
		advance := lo
		if advance == 0 {
			// Even one byte exceeds the overlap: drop it rather than loop.
			advance = cut
		}
		remaining = remaining[advance:]
	}
	return chunks
}
