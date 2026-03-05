package com.example.fruitidentifier;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import androidx.appcompat.app.AppCompatActivity;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

public class MainActivity extends AppCompatActivity {
    private ImageView imageView;
    private TextView resultText;
    private Button cameraButton, galleryButton, identifyButton;
    private Bitmap currentBitmap;

    // AI model variables
    private List<String> labels = new ArrayList<>();
    private static final String MODEL_FILE = "model.tflite";
    private static final String LABEL_FILE = "labels.txt";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // Initialize views
        imageView = findViewById(R.id.imageView);
        resultText = findViewById(R.id.resultText);
        cameraButton = findViewById(R.id.cameraButton);
        galleryButton = findViewById(R.id.galleryButton);
        identifyButton = findViewById(R.id.identifyButton);

        // Load fruit labels
        loadLabels();

        // Set up button click listeners
        cameraButton.setOnClickListener(v -> openCamera());
        galleryButton.setOnClickListener(v -> openGallery());
        identifyButton.setOnClickListener(v -> identifyFruit());
    }

    private void loadLabels() {
        try {
            InputStream inputStream = getAssets().open(LABEL_FILE);
            BufferedReader reader = new BufferedReader(new InputStreamReader(inputStream));
            String line;
            while ((line = reader.readLine()) != null) {
                labels.add(line.split(" ")[1]); // Get just the fruit name (Apple, Banana, etc.)
            }
            reader.close();
            Log.d("FruitIdentifier", "Loaded " + labels.size() + " labels");
        } catch (IOException e) {
            Log.e("FruitIdentifier", "Error loading labels", e);
            resultText.setText("Error loading fruit labels");
        }
    }

    private void openCamera() {
        Intent cameraIntent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        startActivityForResult(cameraIntent, 100);
    }

    private void openGallery() {
        Intent galleryIntent = new Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI);
        galleryIntent.setType("image/*");
        startActivityForResult(galleryIntent, 200);
    }

    private void identifyFruit() {
        if (currentBitmap == null) {
            resultText.setText("Please select an image first");
            return;
        }

        try {
            // Show loading message
            resultText.setText("Analyzing fruit...");

            // Run the AI model
            String result = runModel(currentBitmap);
            resultText.setText(result);

        } catch (Exception e) {
            Log.e("FruitIdentifier", "AI Error: " + e.getMessage(), e);
            resultText.setText("AI Error: " + e.getMessage());
        }
    }

    private String runModel(Bitmap bitmap) {
        try {
            // Step 1: Resize image to what the model expects (224x224 is common)
            Bitmap resizedBitmap = Bitmap.createScaledBitmap(bitmap, 224, 224, true);

            // Step 2: Convert bitmap to float array (normalized to 0-1)
            float[][][][] input = preprocessBitmap(resizedBitmap);

            // Step 3: Load the model and run inference
            try (org.tensorflow.lite.Interpreter interpreter = new org.tensorflow.lite.Interpreter(loadModelFile())) {

                // Create output array - size depends on number of fruits (8 in your case)
                float[][] output = new float[1][8];

                // Run the model
                interpreter.run(input, output);

                // Step 4: Process results
                return processResults(output[0]);
            }

        } catch (Exception e) {
            throw new RuntimeException("Model execution failed: " + e.getMessage());
        }
    }

    private float[][][][] preprocessBitmap(Bitmap bitmap) {
        int width = 224;
        int height = 224;

        float[][][][] input = new float[1][height][width][3]; // [batch, height, width, channels]

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = bitmap.getPixel(x, y);

                // Extract RGB components and normalize to [0,1]
                input[0][y][x][0] = ((pixel >> 16) & 0xFF) / 255.0f; // Red
                input[0][y][x][1] = ((pixel >> 8) & 0xFF) / 255.0f;  // Green
                input[0][y][x][2] = (pixel & 0xFF) / 255.0f;         // Blue
            }
        }

        return input;
    }

    private ByteBuffer loadModelFile() throws IOException {
        InputStream inputStream = getAssets().open(MODEL_FILE);
        byte[] modelData = new byte[inputStream.available()];
        inputStream.read(modelData);
        inputStream.close();

        ByteBuffer buffer = ByteBuffer.allocateDirect(modelData.length);
        buffer.order(ByteOrder.nativeOrder());
        buffer.put(modelData);
        return buffer;
    }

    private String processResults(float[] results) {
        // Find the highest confidence
        int maxIndex = 0;
        float maxConfidence = 0;

        for (int i = 0; i < results.length; i++) {
            if (results[i] > maxConfidence) {
                maxConfidence = results[i];
                maxIndex = i;
            }
        }

        String fruitName = labels.get(maxIndex);
        float confidencePercent = maxConfidence * 100;

        // If it's NotAFruit class
        if (fruitName.equals("NotAFruit")) {
            return "This doesn't appear to be a fruit";
        }

        // LOWER THRESHOLD: 50% confidence required
        if (maxConfidence < 0.50f) {
            return "I can't confidently identify this";
        }

        return String.format("Fruit: %s\nConfidence: %.1f%%", fruitName, confidencePercent);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);

        if (resultCode == RESULT_OK) {
            if (requestCode == 100 && data != null) {
                // Handle camera result
                Bundle extras = data.getExtras();
                currentBitmap = (Bitmap) extras.get("data");
                imageView.setImageBitmap(currentBitmap);
                resultText.setText("Image ready - click Identify Fruit");
            }
            else if (requestCode == 200 && data != null) {
                // Handle gallery result
                Uri imageUri = data.getData();
                try {
                    InputStream inputStream = getContentResolver().openInputStream(imageUri);
                    currentBitmap = BitmapFactory.decodeStream(inputStream);
                    imageView.setImageBitmap(currentBitmap);
                    resultText.setText("Image ready - click Identify Fruit");
                } catch (Exception e) {
                    resultText.setText("Error loading image");
                }
            }
        }
    }
}