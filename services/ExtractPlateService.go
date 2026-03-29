package services

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"log"
	"mime/multipart"
	"regexp"
	"sort"
	"strings"
	"unicode"

	vision "google.golang.org/api/vision/v1"
)

type ExtractPlateService struct {
	visionService vision.Service
	log           log.Logger
}

func NewExtractPlateService(visionService vision.Service) *ExtractPlateService {
	return &ExtractPlateService{
		visionService: visionService,
		log:           *log.Default(),
	}
}

func (eps *ExtractPlateService) ExtractLicensePlateFromImage(file multipart.File) ([]string, error) {
	raw, err := eps.doRequestToVision(file)
	if err != nil {
		return nil, err
	}

	plates, err := eps.extractPlatesFromRaw(raw)
	if err != nil {
		return nil, err
	}

	return plates, nil
}

func (eps *ExtractPlateService) doRequestToVision(file multipart.File) (string, error) {
	bytesImg, err := io.ReadAll(file)
	if err != nil {
		return "", err
	}

	responses, err := eps.visionService.Images.Annotate(
		&vision.BatchAnnotateImagesRequest{
			Requests: []*vision.AnnotateImageRequest{
				{
					Features: []*vision.Feature{
						{
							Type: "DOCUMENT_TEXT_DETECTION",
						},
					},
					Image: &vision.Image{
						Content: base64.StdEncoding.EncodeToString(bytesImg),
					},
				},
			},
		},
	).Do()
	if err != nil {
		return "", err
	}

	// string para bytes

	debug, err := json.MarshalIndent(responses.Responses[0], "", " ")
	if err != nil {
		panic(err)
	}
	eps.log.Printf("responses: %s\n", debug)
	plates, err := ExtractPlatesFromVision(responses)
	eps.log.Printf("plates: %v\n", plates)
	panic("debug")
	raw, err := eps.extractRawData(responses)
	if err != nil {
		return "", err
	}
	eps.log.Println("raw data: " + raw)
	return raw, err
}

func (eps *ExtractPlateService) extractRawData(response *vision.BatchAnnotateImagesResponse) (string, error) {
	if len(response.Responses) > 0 {
		return response.Responses[0].FullTextAnnotation.Text, nil
	}
	return "", nil
}

func (eps *ExtractPlateService) extractPlatesFromRaw(raw string) ([]string, error) {
	vehicleType := eps.classifyFromRaw(raw)
	eps.log.Println("detected vehicle type:", vehicleType)
	lines := strings.Split(raw, "\n")
	plates := []string{}
	switch vehicleType {
	case "motorcycle":
		for i := 0; i < len(lines)-1; i++ {
			a := strings.TrimSpace(lines[i])
			b := strings.TrimSpace(lines[i+1])

			if isThreeLetters(a) && isFourDigits(b) {
				merged := a + b
				normalized := eps.normalizePlateCharacters(merged)
				plates = append(plates, normalized)
			}
		}

		// 2) Se não encontrou pelo padrão estrutural, tenta regex de placa normal
		if len(plates) == 0 {
			for _, s := range lines {
				if eps.isValidPlate(s) {
					plates = append(plates, eps.normalizePlateCharacters(s))
				}
			}
		}

		if len(plates) == 0 {
			return nil, errors.New("no valid plate recognized")
		}
		return plates, nil

	case "car":
		for _, s := range lines {
			if eps.isValidPlate(s) {
				plates = append(plates, eps.fixMercosulPlate(eps.normalizePlateCharacters(s)))
			}
		}
	}
	if len(plates) == 0 {
		return nil, errors.New("no valid plate recognized")
	}

	return plates, nil
}

func (eps *ExtractPlateService) isValidPlate(s string) bool {
	// padrão antigo: AAA1234
	oldPlate := regexp.MustCompile(`^[A-Za-z]{3}-?[0-9]{4}$`)
	// padrão mercosul: AAA1A23
	newPlate := regexp.MustCompile(`^[A-Za-z]{3}[0-9]{1}[A-Za-z]{1}[0-9]{2}$`)

	return oldPlate.MatchString(s) || newPlate.MatchString(s)
}

func (eps *ExtractPlateService) normalizePlateCharacters(s string) string {
	// Correções comuns: I <-> 1, O <-> 0
	replacer := strings.NewReplacer(
		"I", "1", "l", "1",
		"O", "0",
	)

	return strings.ToUpper(replacer.Replace(s))
}

func (eps *ExtractPlateService) fixMercosulPlate(plate string) string {
	if len(plate) != 7 {
		return plate
	}

	runes := []rune(plate)

	if unicode.IsDigit(runes[4]) {
		switch runes[4] {
		case '1':
			runes[4] = 'I'
		case '0':
			runes[4] = 'O'
		default:
			runes[4] = 'A'
		}
	}

	return string(runes)
}

func (eps *ExtractPlateService) classifyFromRaw(raw string) string {
	lines := strings.Split(raw, "\n")
	tokens := []string{}

	reClean := regexp.MustCompile(`[^A-Za-z0-9]`)

	// limpa tokens
	for _, l := range lines {
		clean := strings.ToUpper(reClean.ReplaceAllString(l, ""))
		if len(clean) >= 2 && len(clean) <= 7 {
			tokens = append(tokens, clean)
		}
	}

	// 1) padrão carro: um token só de 7 chars
	for _, t := range tokens {
		if len(t) == 7 {
			return "car"
		}
	}

	// 2) padrão moto: dois tokens consecutivos 3 + 4 chars
	for i := 0; i < len(tokens)-1; i++ {
		if len(tokens[i]) == 3 && len(tokens[i+1]) == 4 {
			return "motorcycle"
		}
	}

	return "unknown"
}

func isThreeLetters(s string) bool {
	if len(s) != 3 {
		return false
	}
	for _, r := range s {
		if !unicode.IsLetter(r) {
			return false
		}
	}
	return true
}

func isFourDigits(s string) bool {
	if len(s) != 4 {
		return false
	}
	for _, r := range s {
		if !unicode.IsDigit(r) {
			return false
		}
	}
	return true
}

type WordBox struct {
	Text   string
	X1, Y1 int
	X2, Y2 int
}

// ---------------------------------------------------
// STEP 1 — Extrair palavras com bounding boxes
// ---------------------------------------------------
func ExtractWords(resp *vision.AnnotateImageResponse) []WordBox {
	out := []WordBox{}

	if resp == nil || resp.TextAnnotations == nil || len(resp.TextAnnotations) < 2 {
		return out
	}

	for _, a := range resp.TextAnnotations[1:] {
		v := a.BoundingPoly.Vertices
		if len(v) < 4 {
			continue
		}

		out = append(out, WordBox{
			Text: strings.ToUpper(a.Description),
			X1:   int(v[0].X),
			Y1:   int(v[0].Y),
			X2:   int(v[2].X),
			Y2:   int(v[2].Y),
		})
	}

	return out
}

// ---------------------------------------------------
// STEP 2 — Agrupar palavras por linhas usando Y
// ---------------------------------------------------
func ClusterLines(words []WordBox) [][]WordBox {
	if len(words) == 0 {
		return nil
	}

	// Quanto maior, mais permissivo (afastamento vertical)
	const maxDeltaY = 35

	var lines [][]WordBox

	for _, w := range words {
		placed := false
		for i := range lines {
			if abs(lines[i][0].Y1-w.Y1) < maxDeltaY {
				lines[i] = append(lines[i], w)
				placed = true
				break
			}
		}
		if !placed {
			lines = append(lines, []WordBox{w})
		}
	}

	// Ordenar cada linha pela posição X
	for i := range lines {
		sort.Slice(lines[i], func(a, b int) bool {
			return lines[i][a].X1 < lines[i][b].X1
		})
	}

	// Ordenar linhas por posição Y (superior para inferior)
	sort.Slice(lines, func(a, b int) bool {
		return lines[a][0].Y1 < lines[b][0].Y1
	})

	return lines
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// ---------------------------------------------------
// STEP 3 — Validar formatos de placas (carro/moto)
// ---------------------------------------------------
var (
	regOldCar     = regexp.MustCompile(`^[A-Z]{3}[0-9]{4}$`)           // AAA1234
	regMercosul   = regexp.MustCompile(`^[A-Z]{3}[0-9][A-Z][0-9]{2}$`) // AAA1A23
	regMotoTop    = regexp.MustCompile(`^[A-Z]{3}$`)                   // AAA
	regMotoBottom = regexp.MustCompile(`^[0-9][A-Z][0-9]{2,3}$`)       // 1A23 ou 1A234
)

// ---------------------------------------------------
// STEP 4 — Normalizar caracteres ambíguos
// ---------------------------------------------------
func NormalizePlate(s string) string {
	s = strings.ToUpper(s)

	replacer := strings.NewReplacer(
		"I", "1",
		"L", "1",
		"O", "0",
	)
	s = replacer.Replace(s)

	// corrigir posição da letra no padrão mercosul
	if len(s) == 7 {
		// AAA1A23
		if s[4] >= '0' && s[4] <= '9' {
			// número onde deveria ser letra → converter para possível letra
			// se OCR confundiu 0/O, 1/I etc é corrigido em cima
			// se realmente for número, mantemos
		}
	}

	return s
}

// ---------------------------------------------------
// STEP 5 — Reconstruir placa a partir das linhas
// ---------------------------------------------------
func ReconstructPlate(lines [][]WordBox) []string {

	var plates []string

	for _, line := range lines {

		// tentar placa de carro (1 linha)
		oneLine := concatWords(line)
		norm := NormalizePlate(oneLine)

		if regOldCar.MatchString(norm) || regMercosul.MatchString(norm) {
			plates = append(plates, norm)
		}
	}

	// tentar placa de moto (2 linhas)
	if len(lines) >= 2 {

		for i := 0; i < len(lines)-1; i++ {
			top := concatWords(lines[i])
			bottom := concatWords(lines[i+1])

			if regMotoTop.MatchString(top) && regMotoBottom.MatchString(bottom) {
				merged := NormalizePlate(top + bottom)
				plates = append(plates, merged)
			}
		}
	}

	return plates
}

func concatWords(words []WordBox) string {
	out := ""
	for _, w := range words {
		out += w.Text
	}
	return out
}

// ---------------------------------------------------
// STEP 6 — Função principal pronta
// ---------------------------------------------------
func ExtractPlatesFromVision(resp *vision.BatchAnnotateImagesResponse) ([]string, error) {
	if resp == nil || len(resp.Responses) == 0 {
		return nil, errors.New("empty vision response")
	}

	r := resp.Responses[0]

	words := ExtractWords(r)
	if len(words) == 0 {
		return nil, errors.New("no words extracted")
	}

	lines := ClusterLines(words)
	if len(lines) == 0 {
		return nil, errors.New("no lines detected")
	}

	plates := ReconstructPlate(lines)
	if len(plates) == 0 {
		return nil, errors.New("no valid plates detected")
	}

	return plates, nil
}
