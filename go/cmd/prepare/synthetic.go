package main

import (
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/tigawanna/local-rag-evals/go/corpus"
)

// The synthetic set imitates CraVfted's library: job posts, resumes and cover
// letters. It is generated from a fixed seed, so it is identical on every
// machine and needs no download.
//
// Labelled docs and distractors draw from disjoint pools of roles, skills,
// companies and surnames, so padding the corpus can add noise but can never
// add a doc that should have been relevant and is not labelled.

// role is one job family. Duties use the words a posting would; paraphrase
// describes the same work with none of those words, for paraphrase queries.
type role struct {
	title      string
	domain     string
	duties     []string
	skills     []string
	paraphrase []string
}

// labelledRoles: two roles in each of eight domains.
var labelledRoles = []role{
	{"Site Reliability Engineer", "infrastructure", []string{"run production services with high uptime", "own the on-call rotation and incident reviews", "automate deployments and capacity planning"}, []string{"Kubernetes", "Terraform", "Prometheus", "Grafana"}, []string{"someone who keeps live servers from going down", "person who gets paged at night when the website breaks"}},
	{"Database Administrator", "infrastructure", []string{"tune PostgreSQL clusters and query plans", "manage backups, replication and failover", "plan schema migrations with zero downtime"}, []string{"PostgreSQL", "pgBouncer", "Patroni", "Ansible"}, []string{"looks after where the company keeps its records", "expert who makes slow data lookups fast"}},
	{"Clinical Data Analyst", "healthcare", []string{"analyse patient outcomes from hospital records", "build dashboards for ward managers", "validate trial data against study protocols"}, []string{"SAS", "REDCap", "Tableau", "HL7"}, []string{"numbers person working with medical studies", "turns hospital figures into insight about who gets better"}},
	{"Registered Nurse", "healthcare", []string{"provide bedside care on a busy surgical ward", "administer medication and monitor vital signs", "educate patients and families before discharge"}, []string{"triage", "phlebotomy", "wound care", "Epic"}, []string{"looks after sick people in a clinic", "caregiver who works shifts helping those recovering from operations"}},
	{"Quantitative Analyst", "finance", []string{"model credit risk and price derivatives", "backtest trading strategies on tick data", "report value-at-risk to the trading desk"}, []string{"stochastic calculus", "kdb+", "QuantLib", "MATLAB"}, []string{"maths expert at a bank predicting market moves", "builds formulas that decide how much an option is worth"}},
	{"Payroll Specialist", "finance", []string{"process monthly payroll for 800 employees", "reconcile statutory deductions and pension contributions", "answer staff questions about payslips"}, []string{"Sage", "PAYE", "NSSF", "Excel macros"}, []string{"makes sure everyone gets paid the right amount on time", "handles salaries and the tax taken from them"}},
	{"Curriculum Designer", "education", []string{"design lesson plans and assessments for secondary science", "align course material with the national syllabus", "train teachers on new learning materials"}, []string{"Moodle", "instructional design", "Bloom's taxonomy", "SCORM"}, []string{"plans what pupils should learn each term", "creates school study programmes and tests"}},
	{"Early Childhood Teacher", "education", []string{"lead a classroom of four and five year olds", "plan play-based activities for literacy and numeracy", "keep parents updated on each child's progress"}, []string{"Montessori", "phonics", "safeguarding", "EYFS"}, []string{"works with little kids before primary school", "nursery educator for toddlers"}},
	{"Solar Installation Technician", "energy", []string{"install rooftop photovoltaic arrays and inverters", "commission battery storage systems", "inspect wiring against electrical code"}, []string{"PV design", "inverter commissioning", "lithium battery storage", "NABCEP"}, []string{"puts panels on roofs to make power from sunlight", "hands-on person setting up green electricity at homes"}},
	{"Carbon Accounting Analyst", "energy", []string{"measure scope 1, 2 and 3 emissions", "prepare sustainability disclosures for auditors", "model decarbonisation pathways for the board"}, []string{"GHG Protocol", "CDP reporting", "life cycle assessment", "SBTi"}, []string{"tracks how much pollution a business is responsible for", "helps companies count and cut their climate impact"}},
	{"Fleet Operations Manager", "logistics", []string{"schedule a fleet of 120 delivery trucks", "cut fuel cost with route optimisation", "manage driver compliance and vehicle maintenance"}, []string{"telematics", "route optimisation", "Samsara", "last-mile delivery"}, []string{"runs the vans that bring parcels to people's doors", "boss of the drivers and lorries"}},
	{"Warehouse Inventory Controller", "logistics", []string{"run cycle counts across three distribution centres", "investigate stock discrepancies and shrinkage", "configure bin locations in the warehouse system"}, []string{"SAP EWM", "cycle counting", "RF scanners", "FIFO"}, []string{"keeps track of every box on the shelves", "makes sure the stockroom numbers match what is really there"}},
	{"Technical Writer", "media", []string{"write API reference and developer guides", "maintain docs-as-code pipelines", "interview engineers to explain new features"}, []string{"Markdown", "Docusaurus", "OpenAPI", "DITA"}, []string{"explains complicated software in plain words", "author of manuals for programmers"}},
	{"Podcast Producer", "media", []string{"produce a weekly interview show", "edit audio and mix music beds", "book guests and grow the listener audience"}, []string{"Adobe Audition", "Descript", "RSS feeds", "audio mastering"}, []string{"makes radio-style shows people listen to on their phones", "records and cuts talk shows for streaming"}},
	{"Penetration Tester", "security", []string{"run authorised attacks against web applications", "write findings reports with remediation advice", "test internal networks for privilege escalation"}, []string{"Burp Suite", "Metasploit", "OSCP", "Nmap"}, []string{"hired hacker who breaks in to show where the holes are", "ethical intruder testing company defences"}},
	{"Game Level Designer", "gaming", []string{"build levels and encounters for an action game", "script quests and enemy behaviour", "playtest and tune difficulty curves"}, []string{"Unreal Engine", "Blueprints", "Houdini", "level blockout"}, []string{"creates the worlds players explore in video games", "makes the stages and puzzles in console titles"}},
}

// vagueQueries describe a whole domain loosely; every labelled doc of that
// domain is relevant.
var vagueQueries = map[string][]string{
	"infrastructure": {"backend ops stuff", "keeping computer systems running"},
	"healthcare":     {"something in medicine", "hospital jobs"},
	"finance":        {"money related roles", "working with accounts and markets"},
	"education":      {"teaching", "schools and learning"},
	"energy":         {"climate and clean power work", "renewables"},
	"logistics":      {"supply chain", "moving goods around"},
	"media":          {"creative writing and content", "audio and words"},
	"security":       {"cyber security", "protecting against hackers"},
	"gaming":         {"video games industry", "making games"},
}

// distractorRoles never overlap labelled roles, skills or domains.
var distractorRoles = []role{
	{"Retail Store Manager", "retail", []string{"lead a team of twenty sales associates", "own the store's monthly sales targets", "plan visual merchandising and promotions"}, []string{"POS systems", "merchandising", "loss prevention"}, nil},
	{"Hotel Front Desk Supervisor", "hospitality", []string{"manage check-in and guest requests", "train receptionists on the booking system", "resolve complaints with care"}, []string{"Opera PMS", "guest relations", "night audit"}, nil},
	{"Sous Chef", "hospitality", []string{"run the kitchen line during dinner service", "order produce and control food cost", "develop seasonal menus with the head chef"}, []string{"HACCP", "menu costing", "pastry"}, nil},
	{"Construction Site Foreman", "construction", []string{"supervise crews on a residential build", "enforce site safety rules daily", "coordinate subcontractors and deliveries"}, []string{"OSHA 30", "blueprint reading", "concrete formwork"}, nil},
	{"Quantity Surveyor", "construction", []string{"prepare bills of quantities", "value variations and interim payments", "control project budgets"}, []string{"CostX", "NRM2", "tendering"}, nil},
	{"Paralegal", "legal", []string{"draft contracts and court filings", "manage case files and deadlines", "research precedents for attorneys"}, []string{"Westlaw", "e-discovery", "conveyancing"}, nil},
	{"Agronomist", "agriculture", []string{"advise farmers on soil and crop health", "run field trials for new seed varieties", "plan irrigation and fertiliser schedules"}, []string{"soil testing", "integrated pest management", "drip irrigation"}, nil},
	{"Dairy Farm Manager", "agriculture", []string{"run milking operations for 300 cows", "manage herd health and breeding records", "supervise farm workers"}, []string{"herd management", "silage", "milking parlour"}, nil},
	{"CNC Machinist", "manufacturing", []string{"set up and run CNC lathes and mills", "read engineering drawings and tolerances", "inspect parts with micrometers"}, []string{"G-code", "Mastercam", "GD&T"}, nil},
	{"Quality Control Inspector", "manufacturing", []string{"inspect incoming materials and finished goods", "log non-conformances", "support ISO audits"}, []string{"ISO 9001", "statistical process control", "calipers"}, nil},
	{"Real Estate Agent", "real estate", []string{"list and show residential properties", "negotiate offers for buyers and sellers", "build a local client network"}, []string{"MLS", "property valuation", "open houses"}, nil},
	{"Property Manager", "real estate", []string{"manage tenants across six apartment blocks", "collect rent and handle arrears", "arrange repairs with contractors"}, []string{"Yardi", "lease administration", "tenant screening"}, nil},
	{"Fitness Coach", "sports", []string{"design strength programmes for members", "run group classes", "track client progress"}, []string{"kettlebells", "nutrition coaching", "CrossFit"}, nil},
	{"Football Scout", "sports", []string{"watch youth matches and assess players", "write scouting reports", "track transfer targets"}, []string{"Wyscout", "player profiling", "video analysis"}, nil},
	{"Aircraft Maintenance Engineer", "aviation", []string{"inspect and repair airframes and engines", "sign off maintenance logs", "follow airworthiness directives"}, []string{"B1 licence", "borescope", "EASA Part 66"}, nil},
	{"Flight Attendant", "aviation", []string{"ensure passenger safety on board", "serve meals and drinks", "handle in-flight emergencies"}, []string{"first aid", "cabin safety", "customer service"}, nil},
	{"Customs Officer", "public sector", []string{"inspect cargo at the port of entry", "assess duties on imports", "detect smuggling"}, []string{"tariff classification", "X-ray screening", "border control"}, nil},
	{"Town Planner", "public sector", []string{"review planning applications", "consult residents on zoning changes", "draft local development plans"}, []string{"GIS zoning", "planning law", "urban design"}, nil},
	{"Event Coordinator", "events", []string{"plan conferences and weddings", "negotiate with venues and caterers", "manage on-the-day logistics"}, []string{"Cvent", "vendor management", "event budgeting"}, nil},
	{"Interior Designer", "design", []string{"design residential interiors", "source furniture and finishes", "present mood boards to clients"}, []string{"SketchUp", "space planning", "colour theory"}, nil},
	{"Hair Stylist", "beauty", []string{"cut, colour and style hair", "advise clients on hair care", "keep the salon station tidy"}, []string{"balayage", "keratin treatments", "barbering"}, nil},
	{"Veterinary Technician", "animal care", []string{"assist vets with surgery on pets", "take x-rays and run lab tests", "calm anxious animals"}, []string{"anaesthesia monitoring", "radiography", "animal handling"}, nil},
	{"Insurance Claims Adjuster", "insurance", []string{"investigate property damage claims", "inspect sites and interview claimants", "settle claims fairly"}, []string{"Xactimate", "loss assessment", "fraud detection"}, nil},
	{"Translator", "languages", []string{"translate legal and marketing texts", "proofread translations", "build glossaries"}, []string{"SDL Trados", "localisation", "Swahili"}, nil},
}

var (
	firstNames      = []string{"Amara", "Wanjiru", "Kofi", "Lena", "Mateo", "Priya", "Tomasz", "Aisha", "Jonas", "Mei", "Diego", "Fatuma", "Ingrid", "Kwame", "Sofia", "Ravi", "Nia", "Elias", "Chiara", "Omar", "Hana", "Lucas", "Zainab", "Pavel"}
	labelledSurname = []string{"Okafor", "Kamau", "Mensah", "Fischer", "Alvarez", "Raman", "Nowak", "Bello", "Lindqvist", "Tanaka", "Moreau", "Achieng", "Haddad", "Petrov", "Oyelaran", "Castillo", "Mwangi", "Sorensen", "Ibrahim", "Kowalczyk"}
	distractSurname = []string{"Smith", "Garcia", "Brown", "Wilson", "Taylor", "Anderson", "Thomas", "Moore", "Martin", "Jackson", "Lee", "White", "Harris", "Clark", "Lewis", "Young", "Walker", "Hall", "Allen", "King", "Wright", "Scott", "Green", "Baker", "Adams", "Nelson", "Hill", "Campbell", "Mitchell", "Roberts"}
	labelledCoA     = []string{"Kestrel", "Baobab", "Obsidian", "Marula", "Tidewater", "Saffron", "Ironbark", "Lumen", "Granite", "Zephyr", "Acacia", "Cobalt", "Juniper", "Meridian", "Pangolin", "Quartz"}
	labelledCoB     = []string{"Analytics", "Health", "Capital", "Labs", "Logistics", "Media", "Energy", "Systems"}
	distractCoA     = []string{"North", "Blue", "Silver", "Summit", "River", "Oak", "Bright", "Harbor", "Pioneer", "Golden", "Prime", "Urban", "Metro", "Coastal", "Valley", "Eagle", "Crown", "Liberty", "Apex", "Heritage"}
	distractCoB     = []string{"Group", "Partners", "Holdings", "Co", "Enterprises", "Services", "Solutions", "Works", "Industries", "Associates"}
	locations       = []string{"Nairobi", "Lagos", "Berlin", "Lisbon", "Cape Town", "Toronto", "remote"}
	locationPhrase  = map[string]string{"Nairobi": "in Kenya's capital", "Lagos": "in Nigeria's biggest city", "Berlin": "in the German capital", "Lisbon": "in Portugal", "Cape Town": "in the Western Cape", "Toronto": "in Ontario", "remote": "working from home"}
	seniorities     = []string{"Junior", "Mid-level", "Senior", "Lead"}
)

// synthDoc carries the facts a doc was generated from, for labelling.
type synthDoc struct {
	doc      corpus.Doc
	role     role
	location string
	person   string
	company  string
}

func prepareSynthetic(dataDir string) error {
	rng := rand.New(rand.NewPCG(42, 2026))
	labelled := generateLabelled(rng)
	queries := generateQueries(rng, labelled)
	distractors := generateDistractors(rand.New(rand.NewPCG(7, 50000)), 50000)

	docs := make([]corpus.Doc, len(labelled))
	for i, d := range labelled {
		docs[i] = d.doc
	}
	out := filepath.Join(dataDir, "synthetic")
	ds := &corpus.Dataset{Name: "synthetic", Docs: docs, Queries: queries}
	if err := ds.Validate(); err != nil {
		return err
	}
	for name, rows := range map[string]any{"docs.jsonl": docs, "queries.jsonl": queries, "distractors.jsonl": distractors} {
		var err error
		switch r := rows.(type) {
		case []corpus.Doc:
			err = corpus.WriteJSONL(filepath.Join(out, name), r)
		case []corpus.Query:
			err = corpus.WriteJSONL(filepath.Join(out, name), r)
		}
		if err != nil {
			return err
		}
	}
	fmt.Printf("synthetic: %d docs, %d queries %v, %d distractors\n", len(docs), len(queries), ds.KindCounts(), len(distractors))
	return nil
}

func pick[T any](rng *rand.Rand, xs []T) T { return xs[rng.IntN(len(xs))] }

// shuffled returns k distinct items of xs in random order.
func shuffled[T any](rng *rand.Rand, xs []T, k int) []T {
	c := slices.Clone(xs)
	rng.Shuffle(len(c), func(i, j int) { c[i], c[j] = c[j], c[i] })
	return c[:min(k, len(c))]
}

func generateLabelled(rng *rand.Rand) []synthDoc {
	var out []synthDoc
	// Unique company and person names for the labelled side, so exact-name
	// queries have a known answer.
	var companies []string
	for _, a := range labelledCoA {
		for _, b := range labelledCoB {
			companies = append(companies, a+" "+b)
		}
	}
	rng.Shuffle(len(companies), func(i, j int) { companies[i], companies[j] = companies[j], companies[i] })
	var people []string
	for _, f := range firstNames {
		for _, s := range labelledSurname {
			people = append(people, f+" "+s)
		}
	}
	rng.Shuffle(len(people), func(i, j int) { people[i], people[j] = people[j], people[i] })

	n := 0
	for ri, r := range labelledRoles {
		var jobs, resumes []synthDoc
		for j := 0; j < 6; j++ {
			company := companies[0]
			companies = companies[1:]
			loc := pick(rng, locations)
			n++
			jobs = append(jobs, synthDoc{doc: corpus.Doc{
				ID: fmt.Sprintf("job-%03d", n), Collection: "job",
				Title: fmt.Sprintf("%s %s at %s", pick(rng, seniorities), r.title, company),
				Text:  jobText(rng, r, company, loc, r.skills),
			}, role: r, location: loc, company: company})
		}
		for j := 0; j < 4; j++ {
			person := people[0]
			people = people[1:]
			loc := pick(rng, locations)
			n++
			resumes = append(resumes, synthDoc{doc: corpus.Doc{
				ID: fmt.Sprintf("resume-%03d", n), Collection: "resume",
				Title: person + " – " + r.title,
				Text:  resumeText(rng, r, person, loc, ri),
			}, role: r, location: loc, person: person})
		}
		for j := 0; j < 2; j++ {
			res, job := resumes[j], jobs[j]
			n++
			out = append(out, synthDoc{doc: corpus.Doc{
				ID: fmt.Sprintf("letter-%03d", n), Collection: "cover_letter",
				Title: fmt.Sprintf("Cover letter – %s, %s", job.company, r.title),
				Text:  letterText(rng, r, res.person, job.company),
			}, role: r, location: res.location, person: res.person, company: job.company})
		}
		out = append(out, jobs...)
		out = append(out, resumes...)
	}
	return out
}

func jobText(rng *rand.Rand, r role, company, loc string, skills []string) string {
	where := "based in " + loc
	if loc == "remote" {
		where = "fully remote"
	}
	duties := shuffled(rng, r.duties, len(r.duties))
	s := shuffled(rng, skills, 3)
	return fmt.Sprintf("%s is hiring a %s, %s. In this role you will %s, %s and %s. "+
		"You have %d+ years of experience and are comfortable with %s, %s and %s. "+
		"We offer a competitive salary, health cover and flexible hours. Apply with your CV.",
		company, r.title, where, duties[0], duties[1], duties[2], 2+rng.IntN(7), s[0], s[1], s[2])
}

func resumeText(rng *rand.Rand, r role, person, loc string, roleIndex int) string {
	years := 2 + rng.IntN(12)
	duties := shuffled(rng, r.duties, 2)
	s := shuffled(rng, r.skills, 3)
	// A previous employer drawn from the distractor pool: realistic, and
	// never one of the labelled companies that exact-name queries look for.
	prev := pick(rng, distractCoA) + " " + pick(rng, distractCoB)
	where := loc
	if loc == "remote" {
		where = "a remote team"
	}
	return fmt.Sprintf("%s. %s with %d years of experience, currently in %s. "+
		"At %s I %s and %s. Skills: %s, %s, %s. "+
		"Education: degree relevant to %s work. Languages: English, %s.",
		person, r.title, years, where, prev, duties[0], duties[1], s[0], s[1], s[2], r.domain, pick(rng, []string{"French", "Swahili", "German", "Portuguese", "Yoruba"}))
}

func letterText(rng *rand.Rand, r role, person, company string) string {
	duty := pick(rng, r.duties)
	skill := pick(rng, r.skills)
	return fmt.Sprintf("Dear hiring team at %s, I am writing to apply for the %s position. "+
		"In my current job I %s, and I have built deep experience with %s. "+
		"I admire how %s approaches its work and would love to contribute. "+
		"Thank you for considering my application. Kind regards, %s",
		company, r.title, duty, skill, company, person)
}

// generateQueries writes the four kinds and labels them from the facts the
// docs were generated from (keyword queries: from the text itself).
func generateQueries(rng *rand.Rand, docs []synthDoc) []corpus.Query {
	var out []corpus.Query
	add := func(kind, text string, rel []string) {
		if len(rel) == 0 {
			return
		}
		out = append(out, corpus.Query{ID: fmt.Sprintf("syn-%03d", len(out)+1), Text: text, Relevant: rel, Kind: kind})
	}
	where := func(pred func(synthDoc) bool) []string {
		var ids []string
		for _, d := range docs {
			if pred(d) {
				ids = append(ids, d.doc.ID)
			}
		}
		return ids
	}

	// exact-name: 16 companies (their job + any cover letter to them) and 16
	// people (their resume + their cover letters), typed as a user would.
	var companies, people []string
	for _, d := range docs {
		if d.doc.Collection == "job" {
			companies = append(companies, d.company)
		}
		if d.doc.Collection == "resume" {
			people = append(people, d.person)
		}
	}
	for _, c := range shuffled(rng, companies, 16) {
		add(corpus.KindExactName, c, where(func(d synthDoc) bool { return d.company == c }))
	}
	for _, p := range shuffled(rng, people, 16) {
		text := p
		if rng.IntN(2) == 0 {
			text = strings.ToLower(p)
		}
		add(corpus.KindExactName, text, where(func(d synthDoc) bool { return d.person == p }))
	}

	// keyword: one or two skills (and sometimes a city); relevant = every doc
	// whose text has all of the words, as whole words.
	for len(kindCount(out, corpus.KindKeyword)) < 32 {
		r := pick(rng, labelledRoles)
		terms := shuffled(rng, r.skills, 1+rng.IntN(2))
		if rng.IntN(3) == 0 {
			terms = append(terms, pick(rng, locations[:6]))
		}
		text := strings.Join(terms, " ")
		if slices.ContainsFunc(out, func(q corpus.Query) bool { return q.Text == text }) {
			continue
		}
		add(corpus.KindKeyword, text, where(func(d synthDoc) bool {
			for _, t := range terms {
				if !containsWord(d.doc.Title+" "+d.doc.Text, t) {
					return false
				}
			}
			return true
		}))
	}

	// paraphrase: a role described without its words, often with a city
	// described without its name.
	for _, r := range labelledRoles {
		for _, p := range r.paraphrase {
			loc := pick(rng, locations)
			if rng.IntN(2) == 0 {
				rel := where(func(d synthDoc) bool { return d.role.title == r.title && d.location == loc })
				if len(rel) > 0 {
					add(corpus.KindParaphrase, p+" "+locationPhrase[loc], rel)
					continue
				}
			}
			add(corpus.KindParaphrase, p, where(func(d synthDoc) bool { return d.role.title == r.title }))
		}
	}

	// vague: a whole domain.
	for _, domain := range corpus.SortedKeys(vagueQueries) {
		for _, text := range vagueQueries[domain] {
			add(corpus.KindVague, text, where(func(d synthDoc) bool { return d.role.domain == domain }))
		}
	}
	return out
}

func kindCount(qs []corpus.Query, kind string) []corpus.Query {
	var out []corpus.Query
	for _, q := range qs {
		if q.Kind == kind {
			out = append(out, q)
		}
	}
	return out
}

// containsWord is a case-insensitive whole-word (or phrase) match.
func containsWord(text, word string) bool {
	re := regexp.MustCompile(`(?i)(^|[^\pL\pN])` + regexp.QuoteMeta(word) + `($|[^\pL\pN])`)
	return re.MatchString(text)
}

// generateDistractors makes n unlabelled rows from the disjoint pools.
func generateDistractors(rng *rand.Rand, n int) []corpus.Doc {
	out := make([]corpus.Doc, 0, n)
	for i := 0; i < n; i++ {
		r := pick(rng, distractorRoles)
		company := pick(rng, distractCoA) + " " + pick(rng, distractCoB)
		person := pick(rng, firstNames) + " " + pick(rng, distractSurname)
		loc := pick(rng, locations)
		// Extra skills so the 3-of-n pick varies; still distractor-only words.
		skills := append(slices.Clone(r.skills), "Microsoft Office", "team leadership", "scheduling")
		switch k := rng.IntN(10); {
		case k < 5:
			out = append(out, corpus.Doc{ID: fmt.Sprintf("d-job-%05d", i), Collection: "job",
				Title: fmt.Sprintf("%s %s at %s", pick(rng, seniorities), r.title, company),
				Text:  jobText(rng, r, company, loc, skills)})
		case k < 9:
			rr := r
			rr.skills = skills
			out = append(out, corpus.Doc{ID: fmt.Sprintf("d-resume-%05d", i), Collection: "resume",
				Title: person + " – " + r.title, Text: resumeText(rng, rr, person, loc, 0)})
		default:
			out = append(out, corpus.Doc{ID: fmt.Sprintf("d-letter-%05d", i), Collection: "cover_letter",
				Title: fmt.Sprintf("Cover letter – %s, %s", company, r.title), Text: letterText(rng, r, person, company)})
		}
	}
	return out
}
