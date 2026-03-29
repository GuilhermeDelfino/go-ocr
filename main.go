package main

import (
	"context"
	"deofino/ocr/services"

	"github.com/gin-gonic/gin"
	"google.golang.org/api/option"
	"google.golang.org/api/vision/v1"
)

func main() {
	ctx := context.Background()

	visionService, err := newVisionService(ctx)
	if err != nil {
		panic(err)
	}

	router := gin.Default()
	platesService := services.NewExtractPlateService(*visionService)
	setRoutes(router, *platesService)

	router.Run()
}

func setRoutes(router *gin.Engine, documentProcessingService services.ExtractPlateService) {
	api := router.Group("/api/v1")
	api.POST("/extract-plates", func(c *gin.Context) {
		fileHeader, err := c.FormFile("image")
		if err != nil {
			c.JSON(400, gin.H{
				"error":   err.Error(),
				"message": "image not found or invalid",
			})
			return
		}
		file, err := fileHeader.Open()
		if err != nil {
			c.JSON(400, gin.H{
				"error":   err.Error(),
				"message": "image not found or invalid",
			})
			return
		}
		defer file.Close()
		plates, err := documentProcessingService.ExtractLicensePlateFromImage(file)

		if err != nil {
			c.JSON(400, gin.H{
				"error":   err.Error(),
				"message": "Error processing image",
			})
			return
		}

		c.JSON(200, gin.H{
			"plates": plates,
		})
	})
	api.POST("/extract-identification", func(c *gin.Context) {
		c.JSON(200, gin.H{
			"message": "ok",
		})
	})
}

func newVisionService(ctx context.Context) (*vision.Service, error) {
	visionService, err := vision.NewService(ctx, option.WithCredentialsFile("keycloak.json"))
	if err != nil {
		panic(err)
	}

	return visionService, nil
}
