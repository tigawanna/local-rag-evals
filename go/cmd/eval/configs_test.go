package main

import "testing"

func TestBuildConfigs(t *testing.T) {
	all := buildConfigs(append(sweepGroups, "scale"))
	seen := map[string]bool{}
	perGroup := map[string]int{}
	for _, c := range all {
		key := c.Group + "/" + c.Name
		if seen[key] {
			t.Errorf("duplicate config %s", key)
		}
		seen[key] = true
		perGroup[c.Group]++
		if c.Dims == 0 && c.Keyword == keywordNone {
			t.Errorf("%s retrieves nothing", key)
		}
		if c.Fusion.Method == "" {
			t.Errorf("%s has no fusion method", key)
		}
	}
	for _, g := range append(sweepGroups, "scale") {
		if perGroup[g] < 2 {
			t.Errorf("group %s has %d configs; a sweep needs at least two", g, perGroup[g])
		}
	}
}
