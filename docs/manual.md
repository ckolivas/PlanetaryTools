# Planetary Tools illustrated user manual

[Project overview and downloads](../README.md) · [PDF edition](../Planetary-Tools-Manual.pdf) · [Development guide](development.md)

Revised **30 November 2026**. Covers application build **1bfeee6**, labelled **1.6.0**. Screenshots show the Linux Qt interface; window appearance can differ on other operating systems. Screenshots of changed controls have been refreshed; unchanged tools retain their earlier illustrations.

## Contents

- [The PT workspace](#the-pt-workspace)
- [Opening and saving images](#opening-and-saving-images)
- [Preview, presets and readouts](#preview-presets-and-readouts)
- [Undo and redo](#undo-and-redo)
- [Scale Image](#scale-image)
- [Rotate and flip](#rotate-and-flip)
- [Crop or expand the canvas](#crop-or-expand-the-canvas)
- [Wavelet Sharpen](#wavelet-sharpen)
- [Adaptive Deconvolution](#adaptive-deconvolution)
- [Wavelet Denoise](#wavelet-denoise)
- [FFT Denoise](#fft-denoise)
- [Moon Enhance](#moon-enhance)
- [Deglow](#deglow)
- [Merge Wavelet Detail](#merge-wavelet-detail)
- [Align RGB](#align-rgb)
- [Colour Correction Matrix](#colour-correction-matrix)
- [Curves](#curves)
- [Extract Component and Invert](#extract-component-and-invert)
- [Levels](#levels)
- [Saturation and Vibrance](#saturation-and-vibrance)
- [Stretch Contrast OKLab](#stretch-contrast-oklab)
- [RGB Compose from Files](#rgb-compose-from-files)
- [RGB Decompose to Files](#rgb-decompose-to-files)
- [Caption](#caption)
- [Derotate/Align](#derotate-align)
- [Correct Optical Aberrations](#correct-optical-aberrations)
- [Animate and motion interpolation](#animate-and-motion-interpolation)
- [Batch Processing](#batch-processing)
- [View, help and updates](#view-help-and-updates)
- [A practical processing sequence](#a-practical-processing-sequence)
- [The author's sharpening workflow](#authors-sharpening-workflow)

<a id="the-pt-workspace"></a>

## The PT workspace

**Getting started**

Planetary Tools (PT) processes already-stacked planetary images. Open a still image, apply tools, compare the preview, and save a processed copy. The central canvas shows your image; the title includes its resolution.

<img src="images/workspace_dock.png" alt="The PT workspace interface" width="760">

### How to use

1. Open an image with File > Open. A colour image enables the RGB tools; some controls are unavailable for grayscale images.
2. Inspect the planet at 100% with the toolbar's 100% button or View > Actual Size (100%) (Ctrl+0); the toolbar's Fit button or View > Fit to Window shows the whole image. Use the Zoom selector, Zoom In/Out or Ctrl + mouse wheel to change magnification. Ordinary scrolling moves around a larger image.
3. Choose a processing tool from Enhance or Colours. Its controls appear in the filter dock while the canvas remains visible.
4. Apply changes with OK, or Cancel to return to the image as it was when the tool opened.

The pointer turns to an hourglass while PT is working on something that cannot be cancelled, such as opening, saving, applying a tool, updating the preview, or running Derotate/Align or Animate. Work with a Cancel button, such as a batch run or Auto in Wavelet Sharpen, keeps the normal pointer.

### Undocking, resizing and reattaching tool panels

The tool panel beside the image can be undocked into a separate floating window. Click its title-bar undock button, then move the window by dragging its title bar. Hover over the undock/reattach and close buttons for help.

Drag an edge or corner of the floating panel to resize it. The resize cursor appears within 10 pixels of the inside edge or corner, so you do not need to grab an exact one-pixel boundary. Curves, FFT Denoise and histogram graphs expand with the panel, allowing finer adjustments without changing the values represented by the graph.

PT remembers each tool's floating size separately, including after restarting. When that tool is reopened while floating, or undocked again, its saved size is restored within the available screen space and the controls' minimum size. This changes the controls' size, not the image resolution or zoom.

When a docked panel is taller than the window, it scrolls, so its OK and Cancel buttons are never out of reach. The readout lines at the top keep their compact height, and any spare height goes to a graph or below the controls.

Click the reattach button, or drag the title bar to the left or right edge of the main window, to dock the panel again at its compact width. Closing a tool panel cancels unapplied changes; use OK to keep them. These dock controls apply to panels attached to the workspace. Tools such as Caption and Rotate already open in separate dialog windows. While Caption or Rotate Image is open, you can still zoom and pan the image. Starting another tool, using Undo or Redo, or using the File menu to open, save or close an image first asks whether to apply or cancel the open one. Apply is unavailable while that window's OK is, for example when a caption does not fit.

<img src="images/workspace_floating.png" alt="Undocked Curves panel enlarged to give its graph more space" width="600">

### Scope of this manual

Screenshots illustrate the documented controls on Linux. Window decoration and keyboard shortcuts can differ on Windows and macOS; the tool names and processing controls are shared.

### Example image

Most figures use the supplied Saturn image PT_4moons.png. Screenshot settings illustrate the controls, not a recommended recipe for every capture.

[Back to contents](#contents)

<a id="opening-and-saving-images"></a>

## Opening and saving images

You can drop one image from your file manager onto the main window to open it. PT uses the usual unsaved-change prompt. Drop multiple image files onto Batch, Derotate/Align, Animate or RGB Compose to add them; duplicate files are skipped. In RGB Compose, filenames determine channel assignment, or drop one file directly onto a Red, Green or Blue field to set that channel.

Drag rows within the Batch, Derotate/Align and Animate file lists to change their order. To take files out of a list, select one or more rows, then click Remove or press Delete. The alignment reference stays attached to the same image. Animate uses capture-time ordering instead when motion interpolation is enabled. File drops and reordering are unavailable while a batch, alignment or animation job is running.

**File > Open / Open Recent / Save / Save As / Close**

PT remembers file-dialog locations and the last selected output format. Save As starts in the last directory used to open an image, with the current image name, and adjusts its extension to the selected format. If the name ends in something other than a supported image extension, such as saturn.v2, the new extension is added after it (saturn.v2.png). RGB Decompose starts the same way, with the image name as its base filename; Animate uses the last open directory when no output path is already entered. Batch keeps its own input/output directory choices. Derotate/Align's output folder picker starts in the folder already entered, or otherwise in the last open directory.

<img src="images/save.png" alt="Opening and saving images interface" width="760">

### How to use

1. Open a file, or choose it from Open Recent. In the file picker, use Favourites on the left and Recent directories below the separator.
2. Filter by an image type or All Images. All Files reveals every file; it does not make an unsupported format readable.
3. Choose Save As for a new output copy. Select the format/bit depth, check the destination and name, then save. Save writes to the current image path.
4. Leave Save workflow with image ticked to keep a record of how the image was made; see [Saving the workflow with the image](#saving-the-workflow-with-the-image) below.
5. Choose File > Close to unload the image and clear its history without quitting. PT asks first if there are unsaved changes, and asks you to finish or cancel an open tool.

<a id="saving-the-workflow-with-the-image"></a>

### Saving the workflow with the image

<img src="images/menu_file.png" alt="File menu with Save Workflow With Image ticked and Apply Workflow to Image" width="270">

Tick Save workflow with image in the Save As dialog, or File > Save Workflow With Image for both Save and Save As. Saving then also writes a .ptbatch workflow beside the image, with the same name (saturn.png gives saturn.ptbatch). It holds the edits applied to the image exactly as Batch Processing's Current workflow would import them, with the saved bit depth as its output depth. Edits with no batch step, such as Caption, are left out, and no workflow is written when none of the edits has one. The option starts on, and turning it off or on again is remembered.

If a .ptbatch of that name already exists, including one from an earlier save of the same image, PT asks whether to replace it. Keep Existing, the default, leaves it unchanged; the image is saved either way.

Load the workflow in Batch Processing with Load workflow to repeat the edits on a folder, or run it on another open image with [Apply Workflow to Image](#apply-workflow-to-image).

### Copying and pasting images

**Edit > Copy Image / Paste Image**

Copy Image (Ctrl+C) places the image on the clipboard as 16-bit sRGB, the same values as a PNG 16-bit save, for pasting into another application or another PT window. It copies the image as last applied: a tool's preview that has not been accepted with OK is not included.

Paste Image (Ctrl+V) opens the clipboard's image as a new untitled image, replacing the open one after the usual unsaved-change prompt; Save then asks for a name. A 16-bit image keeps its 16 bits, and transparency is dropped. If an image file was copied in a file manager instead, Paste opens that file. In text fields, Ctrl+C and Ctrl+V copy and paste text as usual.

On Linux, a copied image may be lost when PT closes unless a clipboard manager keeps it.

### Output choices

TIFF float32 retains floating-point working values. TIFF 16-bit and PNG 16-bit are useful for further processing. PNG 8-bit and JPEG suit delivery; JPEG is lossy. Avoid repeated JPEG editing.

### Working precision

The document is processed as floating-point linear data. A 16-bit export cannot preserve values outside its representable range. Keep a float TIFF if those values matter.

### Input formats

The picker lists TIFF, PNG, JPEG, FITS, BMP and WebP. Actual decoding depends on the format and installed/bundled image readers; the file extension alone is not a guarantee.

[Back to contents](#contents)

<a id="preview-presets-and-readouts"></a>

## Preview, presets and readouts

**Shared filter controls**

Most filter docks share preview, input/output readouts and preset controls. Treat the canvas as the final judge, supported by the measurements above the controls.

<img src="images/wavelet_sharpen.png" alt="Preview, presets and readouts interface" width="420">

### How to use

1. Leave Preview on canvas enabled while adjusting the tool. Turn it off and on to compare against the image as it was when the tool opened.
2. In the Enhance tools (except Merge Wavelet Detail), enable Show difference to replace the canvas view with the preview minus the original. It is available only while Preview on canvas is enabled.
3. Choose Default to start from the built-in settings, Last to recall the last accepted settings, or a named preset. Save stores the settings as a reusable preset and asks before replacing one with the same name. Delete also asks first. Reserved presets cannot be replaced or deleted.
4. Click OK to apply the current settings. Cancel discards the tool session. Turning preview off does not disable the operation when you click OK.

<a id="sliders-and-number-boxes"></a>

### Sliders and number boxes

Most number boxes have a slider. Drag it, or click beside the handle to move in larger steps; the box shows the exact value. To enter an exact value, type it, use the box's arrows, or click in the box and then turn the mouse wheel over it. Turning the wheel over a slider, or over a box you have not clicked in, leaves the value alone, so panels can be scrolled safely. Drop-down lists in tool panels beside the image also ignore the wheel until you click or select them. Slider and box always match, including after a preset or Auto, and are unavailable together.

- Settings with a wide range, such as the Wavelet Sharpen amounts, change more slowly towards the low end of the slider. Saturation, Vibrance, Gamma and the rotation angle change more slowly around the middle, which is no change.
- Some sliders cover only the most useful part of the range: 10% to 400% for Scale Image, 180° either way for rotation, and -2 to 2 for the Colour Correction Matrix. Crop sizes, offsets and borders, and the Caption font size, are limited in the same way. A value typed beyond the slider's range still applies, and the handle stays at the end.
- Batch step settings have the same kind of sliders. In Curves, drag the points on the graph instead; its Input and Output boxes have no sliders and respond to the wheel without being clicked first.

### Input and output

Minimum and maximum levels are shown as percentages. Enhance tools also show brightness increase and a noise score. Output statistics are measured before clipping; they can show values below 0% or above 100%.

### RGB histogram

Levels, Colour Correction Matrix, Saturation and Vibrance, and Stretch Contrast OKLab show a histogram above their controls. Each channel has its own coloured fill and outline. The fills blend where they overlap, so a range shared by all three channels looks grey. Point at the graph to see a level and each channel's pixel count. Curves draws its own histogram behind the graph.

### Show difference

Mid-grey is unchanged; lighter areas were brightened and darker areas dimmed. Each colour channel is compared separately, in the brightness values shown on screen. The difference is auto-scaled so that small changes are visible, so its strength is not comparable between settings. Use it to see where a tool acts: recognisable planetary edges in a denoise difference can indicate lost detail, and halos in a sharpening difference indicate ringing. The view is display only and is never saved; OK applies the normal result.

### Clamping

Clamp to 100% proportionally scales RGB when highlights exceed 100%. Its companion Clamp to 0% also adjusts the black point during that scaling. These controls appear only where applicable; Moon Enhance has none because it never pushes a channel above 100%.

### Noise score

This is a comparative estimate, not a universal quality grade. Inspect real detail, colour speckle and ringing as well as the number. Auto targets are starting constraints, not proof of an optimal result.

[Back to contents](#contents)

<a id="undo-and-redo"></a>

## Undo and redo

**Edit > Undo / Redo**

Undo and Redo include the name of the operation when it is available, for example Undo Levels or Redo FFT Denoise. The image and its grayscale/colour state move together through history.

<img src="images/history.png" alt="Undo and redo interface" width="420">

### How to use

1. Apply a tool with OK, then choose Edit > Undo to return to the preceding image.
2. Choose Redo to reapply that operation. Repeat to move through several processing steps.
3. Making a new edit after Undo starts a new branch and clears the abandoned redo steps. Opening another image clears the current document history.

### Shortcuts

The Edit menu displays the shortcuts used on your platform. Common mappings are Ctrl+Z for Undo and Ctrl+Shift+Z or Ctrl+Y for Redo.

### What history covers

History tracks in-memory image edits, not files already written by Save, batch processing, alignment or animation. Undo does not restore an overwritten disk file.

### Open tool sessions

Finish or cancel the active processing tool when prompted before switching operations or traversing history. Keep saved intermediate images for milestones beyond the in-memory history.

[Back to contents](#contents)

<a id="scale-image"></a>

## Scale Image

**Edit > Scale Image**

Resize the image by percentage or exact pixel dimensions. Scaling changes the pixels in the document, whereas canvas zoom only changes how they are displayed.

<img src="images/scale.png" alt="Scale Image interface" width="420">

### How to use

1. Enter a Scale percentage, Width or Height. With Maintain aspect ratio enabled, the other dimension follows automatically.
2. Disable Maintain aspect ratio only when you intentionally need independent horizontal and vertical dimensions. Scale is then unavailable; set Width and Height separately.
3. Choose an Interpolation method, or leave it on Lanczos.
4. Confirm with OK and check the resolution in the title bar. Undo if the result is unsuitable.

### Interpolation

Interpolation sets how new pixels are worked out from the original ones:

- **Linear** is the softest. It never overshoots, so it adds no bright or dark fringes at edges.
- **Cubic** is sharper than Linear, with slight overshoot at hard edges.
- **Lanczos**, the default, keeps the most fine detail, with the most overshoot. Try Cubic or Linear if enlarging leaves fringes along a limb or around a moon.

Lanczos gives the sharpest results, followed by Cubic and then Linear. The sharpest is not always the best choice:

- **Upscaling before sharpening:** use Cubic. Sharpening exaggerates the overshoot Lanczos leaves at edges, which can show as artefacts.
- **Downscaling:** Linear has a denoising effect, because it smooths noise more than Cubic or Lanczos. It also softens fine detail slightly more.

When shrinking, all three average the original pixels that fall within each new one, which limits false patterns from fine detail. Batch steps and saved workflows keep the method. Ones saved before this option use Lanczos, as they did before.

### Practical use

Crop excess sky before enlarging an image for presentation. Upscaling does not recover detail missing from the capture. Downscaling may be useful for smaller animations or delivery.

### Precision

The dialog accepts fractional percentages. The resulting width and height are whole pixel dimensions. Save a new copy if the original resolution must remain available.

[Back to contents](#contents)

<a id="rotate-and-flip"></a>

## Rotate and flip

**Edit > Rotate Image**

Rotate the frame or mirror it horizontally or vertically. Positive angles rotate counter-clockwise; the canvas normally expands to contain the rotated image.

<img src="images/rotate.png" alt="Rotate and flip interface" width="420">

### How to use

1. Enter an angle or use the 90-degree and 180-degree preset buttons.
2. Select Flip horizontal and/or Flip vertical if needed. These are image mirrors, not changes to channel alignment.
3. Enable Preview to inspect the orientation; you can zoom and pan the image while the window is open. Choose Crop to original size if you want to retain the original canvas dimensions.
4. Click OK to apply, or Cancel to restore the starting image.

### Corners and empty areas

A general-angle rotation introduces empty border pixels. Cropping to the original dimensions can cut off parts of the rotated image. Inspect moons near the frame edge.

### Processing order

If several images need the same orientation, use a consistent operation or a batch step. Derotate/Align is the separate tool for estimating relative image rotation.

[Back to contents](#contents)

<a id="crop-or-expand-the-canvas"></a>

## Crop or expand the canvas

**Edit > Crop/Expand Image**

The dashed box on the canvas is the proposed output area. Crop removes pixels outside it; dimensions larger than the image expand the canvas with black pixels.

<img src="images/crop.png" alt="Crop or expand the canvas interface" width="420">

### How to use

1. Drag a side or corner of the box to resize it. Left-drag inside the box to move it.
2. Ctrl-drag to draw a fresh box. Hold Shift while dragging to pan instead of editing the selection.
3. For exact geometry, enter Width, Height and centre offsets. Positive X moves right; positive Y moves down. Recentre returns both offsets to zero.
4. Use Autocrop to estimate a box from image brightness, then adjust its border and minimum brightness threshold as needed. Confirm with OK.

### Check the outskirts

Autocrop can exclude faint moons or stars when they fall below the selected threshold. Include these deliberately if they are important.

### Expanded canvas

A larger box does not scale the planet. It adds space around the existing pixels; any portion of the original outside the chosen box is still lost on acceptance.

[Back to contents](#contents)

<a id="wavelet-sharpen"></a>

## Wavelet Sharpen

**Enhance > Wavelet Sharpen**

Increase contrast in detail at several spatial scales. Fine affects the smallest structures; Medium, Coarse and Chunky progressively affect larger structures.

<img src="images/wavelet_sharpen.png" alt="Wavelet Sharpen interface" width="420">

### How to use

1. Inspect the planet at 100% zoom. Increase Fine gradually, then add Medium only as needed. Use Coarse and Chunky sparingly for broader structure.
2. Optionally enable Luminance (BT.709) to sharpen brightness detail and add that change back to RGB.
3. For a calculated starting point, set Target noise and Target contrast, then press Auto. Compare the result with preview off. Auto stays pressed until you change a slider, option or target, or click Auto again to release it and keep its amounts; accepted while pressed, it is remembered as Auto, so batch steps from Last values or Current workflow search each image.
4. Check the limb, rings and small bright features before accepting. Follow with denoising if sharpening has amplified noise.

<a id="how-auto-chooses-amounts"></a>

### How Auto chooses amounts

Each slider adds both contrast and noise, and the finer the slider, the more noise it adds for the same contrast. Auto therefore uses the finest sharpening that can reach both targets. If Fine alone reaches Target contrast within Target noise, Auto uses Fine alone; the noise then stays below its target, because no slider adds more noise for that contrast. Otherwise Auto finds the first coarser slider that reaches Target contrast within Target noise on its own, then mixes it with the next finer slider, using as much of the finer one as Target noise allows. The result meets both targets together, as nearly as the sliders' 0.1 steps allow, usually with two neighbouring sliders. If no slider reaches Target contrast within Target noise, Auto raises Chunky to Target noise. An image already noisier than Target noise is left unsharpened.

### Auto: Each RGB channel

On a colour image, tick Each RGB channel before pressing Auto to search red, green and blue separately. Each channel is sharpened until it reaches the targets on its own, so a softer or noisier channel gets its own amounts. This suits channels that differ in sharpness, such as RGB composed from filtered captures. Because every channel is held to the noise target, the combined image is usually less noisy than with a shared search at the same contrast. The search takes a little longer than a shared search. The progress window names each channel as it is searched.

The panel lists the amounts found for each channel below Auto, and the sliders show green's. Per-channel amounts cannot be adjusted by hand. Changing any slider, option or target, or clicking Auto again, releases Auto, and one set of amounts then applies to all three channels. The progress window and the option's tooltip repeat this. Each RGB channel is unavailable while Luminance (BT.709) is ticked, and Luminance does not apply while the per-channel amounts are in use. Accepted while Auto is pressed, the option carries into batch steps, which search each channel of each image.

### Auto: Target noise

Determines how much of the different sharpening sliders Auto applies, according to how much grain is allowed in the final image. Normal values are 3-6.

### Auto: Target contrast

Limits oversharpening when the noise limit has not been reached. Normal values are 15-25 for first-stage sharpening before deconvolution, or 30-40 when Wavelet Sharpen is the sole sharpening endpoint. It limits brightness increase, rather than measuring local texture contrast.

### Luminance for poorer captures

Luminance processing can help poorer-quality captures, but can reduce saturation. The author restores it during final post-processing with Vibrance at 1.15-1.3.

### Too much sharpening

Bright/dark outlines at the limb, grainy cloud detail, rings around moons or coloured fringes are reasons to back off. FFT Denoise is intended for the post-sharpening stage.

[Back to contents](#contents)

<a id="adaptive-deconvolution"></a>

## Adaptive Deconvolution

**Enhance > Adaptive Deconvolution**

Apply a sharpening/deconvolution step with an adjustable Amount. This can be useful as an alternative to, or a restrained final addition after, wavelet sharpening.

<img src="images/adaptive.png" alt="Adaptive Deconvolution interface" width="420">

### How to use

1. Begin with a small Amount and inspect a region containing genuine detail and a bright edge.
2. Contrast Adaptive favours stronger local contrast and is often best reserved for a finalising sharpening step. Leave it off when preparing images for WinJUPOS derotation.
3. Optionally enable Luminance (BT.709). Use Auto with Target noise and Target contrast for an estimated amount. As in Wavelet Sharpen, Auto stays pressed until a setting is changed or it is clicked again and, accepted while pressed, carries into batch steps. Each RGB channel works as in [Wavelet Sharpen](#wavelet-sharpen): Auto finds one amount per channel, the Amount slider shows green's, and changing any setting applies one amount to all channels. Contrast Adaptive still weights every channel by the image's overall contrast.
4. Toggle preview and accept only if the added detail is useful rather than merely grainier.

### Amount and targets

Increasing Amount strengthens the effect, up to a maximum of 100. Presets and batch steps saved with a larger amount are applied at 100. Auto searches for an amount without exceeding the selected noise and brightness-increase constraints.

### Finalising sharpening

For a single stack being finished as a final image, the author enables Contrast Adaptive after Wavelet Sharpen. Judge the combined result. The practical workflow section gives the suggested targets.

### Colour and clipping

Luminance mode can reduce colour noise at the cost of saturation. Watch the output levels and clamp controls when highlights become too bright.

[Back to contents](#contents)

<a id="wavelet-denoise"></a>

## Wavelet Denoise

**Enhance > Wavelet Denoise**

Reduce noise at Fine, Medium and Coarse spatial scales. Unlike FFT Denoise, this tool uses separate scale amounts instead of a frequency cutoff curve.

<img src="images/wavelet_denoise.png" alt="Wavelet Denoise interface" width="420">

### How to use

1. After sharpening, raise Fine until the smallest unwanted texture is reduced.
2. Add Medium for broader grain, and Coarse only when noise remains at larger scales.
3. Compare with preview off at 100% zoom. Reduce the settings if belts, ring detail or tiny moons lose definition.
4. Save a preset for similar captures and click OK when satisfied.

### Fine detail versus noise

Both can occupy the same scales. A smoother image is not automatically a more accurate image.

### Choosing a denoiser

Wavelet Denoise offers direct scale-by-scale control. FFT Denoise shows the power spectrum and a smooth frequency transition. Try each on the same starting image using Undo; stacking strong denoise operations can soften the result.

### Readouts

Use the before/after noise score to support the visual comparison. Output measurements are taken before clipping correction.

[Back to contents](#contents)

<a id="fft-denoise"></a>

## FFT Denoise

**Enhance > FFT Denoise**

Use this mainly after sharpening. A smooth radial frequency filter suppresses high-frequency noise; the graph shows input power in blue and predicted filtered power in red.

<img src="images/fft.png" alt="FFT Denoise interface" width="420">

### How to use

1. Press Auto to estimate Start, Feather width and Curve from the current image. Auto considers negative Start values as well as nonnegative ones.
2. Fine-tune the numbers or drag the green Start and red feather-end markers. Any manual adjustment switches the saved settings to manual mode.
3. Enable Show difference to inspect what the filter changes. Strong recognisable edges in that view can indicate lost detail or ringing.
4. Toggle Preview on canvas, inspect the planet and small moons, then accept or revise the settings.

### Frequency units

100% Nyquist is 0.5 cycles per pixel. Diagonal frequencies extend to about 141.4%. The graph runs to 200% so the feather end stays visible; the darker region past 141.4% holds no image frequencies. Start accepts -141.4% to +141.4%. A negative Start begins attenuation before zero and can reduce even very low frequencies and overall brightness.

### Feather and Curve

Feather is the transition width, not its absolute endpoint, and can be set up to 200%. Negative Curve retains more of the transition; positive Curve suppresses more. Wider transitions generally reduce abrupt-cutoff ringing.

### Auto in batches

Saved Auto mode recalculates for each image after preceding batch steps. Auto is an editable estimate, not a guaranteed optimum. Spectrum analysis uses native pixels, with a bounded subject-centred crop for large images; filtering uses the full image.

[Back to contents](#contents)

<a id="moon-enhance"></a>

## Moon Enhance

**Enhance > Moon Enhance**

Find and brighten compact moons outside the planet and ring protection area while leaving the planet and empty sky alone. The automatic margin estimates the surrounding glow.

<img src="images/moon.png" alt="Moon Enhance interface" width="420">

### How to use

1. Start with Planet margin Auto enabled. Auto follows the local glow around the disk and rings; the displayed number is its largest padding, rather than a uniform margin. If an inner moon is excluded, disable Auto and reduce the margin cautiously; manual values start at 1 pixel.
2. Set Max moons to the number of moons expected in the frame; see Max moons below. Adjust Sensitivity to detect the desired moons. Lower values admit fainter candidates but also more noise.
3. Set Max moon brightness. Enable Retain relative brightness to apply a common boost based on the brightest detected moon. With that enabled, Pseudo-relative brightness gives faint moons a stronger lift while keeping their brightness order: a moon at 1% of the brightest moon targets 10% instead. The maximum gain still limits very faint sources. Leave this off for strict brightness ratios.
4. Adjust Radius scale if the brightening footprint is too tight or too broad, then compare the result at 100% zoom. Show difference highlights exactly which spots were brightened.
5. If a moon is missed, or a false detection is brightened instead, press Enhance to see faint moons, then press Select and click the moon; see [Selecting moons](#selecting-moons).

### Max moons

Max moons keeps at most this many detections, strongest first; it starts at 4. Limit it to the number of moons you expect in the frame rather than leaving it high: any extra detections are noise, hot pixels or glow and will be brightened as if they were moons. Confirm which moons are present before choosing the number, using a tool such as WinJUPOS for the capture time, or press Enhance to show faint moons on the image. If a real moon is missing while Max moons matches the expected count, a stronger false detection may have displaced it; select the moon, raise Sensitivity or adjust the planet margin.

<a id="enhance-view"></a>

### Enhance

Enhance shows the canvas in grey as OKLab lightness, the same view as an OKLab luminance image from Extract Components. Lightness is close to a cube root of linear light, so moons far too faint to see in the normal view stand out from the sky. It shows the preview when Preview on canvas is ticked, otherwise the original. It only changes the display, and it takes turns with Show difference.

<a id="selecting-moons"></a>

### Selecting moons

While Select is pressed, click a moon on the image to choose it; click a circled moon again to remove it, or press Clear to remove them all. Shift-drag pans while selecting. If moons are close together, drag a box around the one you want. A click takes the strongest moon-sized source within about 20 pixels that stands out from the sky noise and from the glow around the planet and rings, so a faint moon just outside the rings can be chosen while the glowing band along the ring edge is passed over. A moon on strong glow is still found when clicked squarely, within about 6 pixels of its centre, and a moon that the current Sensitivity, Planet margin and Max moons settings already brighten automatically can always be selected. If there is none, the panel says so and nothing is selected, and a click on the planet itself is ignored.

Selected moons come first: they are brightened even when they are fainter than Sensitivity allows, or within the planet margin, and they count toward Max moons, so the strongest other detections fill only the remaining places. Selecting the expected moons and setting Max moons to their number therefore brightens exactly those moons. Selections fit this image alone: they are not saved in presets or Last values, and batch steps and Current workflow do not use them.

### Relative brightness

With Retain relative brightness off, each moon is boosted independently toward Max moon brightness. With it on, the brightest moon sets the boost and fainter moons remain proportionally fainter. Enable Pseudo-relative brightness as well to compress that brightness difference using a square-root mapping; this can make a very faint moon visible while preserving which moon is brightest. Pseudo-relative brightness is available only when Retain relative brightness is enabled.

### Limits

Moons already brighter than the target are not dimmed. Very faint detections can hit the gain limit. The boost is also capped so that no colour channel exceeds 100%, which keeps each moon's hue; Moon Enhance therefore has no clamp options. A real moon may be only one pixel across; inspect individual detections rather than expecting a large disk. Strong moons trailed during a derotated stack are kept despite their elongated shape, and peaks at the image border are ignored.

### Protection margin

Auto follows the non-circular disk and ring outline, including Saturn's rings, and estimates the local glow outside it. Its reported margin is the largest local padding, not a circle or a uniform gap around the planet. Compact moons in the outer part of that glow, such as Enceladus close to Saturn's rings, are still detected. In manual mode, a larger margin protects more halo and ring surroundings but may exclude a nearby moon. A smaller one can expose planetary glow to detection.

[Back to contents](#contents)

<a id="deglow"></a>

## Deglow

**Enhance > Deglow**

Reduce diffuse glow surrounding a bright planet while protecting its disk and rings. Single-pixel sources have no special exemption from the background estimate.

<img src="images/deglow.png" alt="Deglow interface" width="420">

### How to use

1. Start with the default controls and compare preview on/off, especially in the sky immediately outside the rings.
2. Adjust Glow scale to follow the spatial size of the diffuse halo. Amount controls how much estimated glow is removed.
3. Lower Protect above or increase Protection margin to protect more of the subject. Feather controls the transition into full glow removal.
4. Leave Blackpoint compensation enabled to darken the remaining sky, or disable it to retain the sky pedestal. Adjust Blackpoint min/max to control its curve.
5. Inspect the planet edge and faint moons, then accept the result.

### Defaults

Amount 100%, Glow scale 7, Protect above 7%, Protection margin 7 pixels and Feather 15 pixels are the current defaults. Blackpoint compensation is on, with min 5.0% and max 10.0%.

### Blackpoint compensation

After glow removal, this option applies a Value curve to the whole image using the same perceptual 0–100% scale as Curves. It sets a Corner point at input **min**, output **0**, and a Smooth point at input **max**, output **max**, retaining the white endpoint. Min must be lower than max. The smooth point can also affect tones above max, just as it does in Curves.

The disk/ring protection mask applies to glow subtraction; the blackpoint curve affects the whole image. Compensation also runs when Amount is zero or no glow is detected. Disable compensation and set Amount to zero to leave the image unchanged. The toggle and both values are saved in presets and available in batch processing.

### Protection threshold

Protect above is relative to the subject peak above the sky, not an absolute file value. Lowering it includes dimmer parts of the disk and rings in the protected region.

### Good comparisons

Look for reduced smooth halo without dark trenches, an abrupt protection boundary, or lost ring detail. Reduce Amount if full subtraction is too strong.

[Back to contents](#contents)

<a id="merge-wavelet-detail"></a>

## Merge Wavelet Detail

**Enhance > Merge Wavelet Detail**

Take fine spatial detail from a second image, such as an aligned near-infrared capture, while using the main colour image as the base.

<img src="images/merge.png" alt="Merge Wavelet Detail interface" width="420">

### How to use

1. Open the main colour image. Choose Merge Wavelet Detail and select the secondary image when prompted.
2. Use a secondary image of the same dimensions and aligned to the main image. Correct mismatches before merging.
3. Choose how many of the finest wavelet scales to transfer. Start with one scale and add more only if the result benefits.
4. Use Scales = 0 or preview off for comparison. Inspect for doubled edges and colour/detail inconsistencies before accepting.

### Scale count

0 leaves the main image unchanged. 1 uses fine detail; 2 adds medium; 3 adds coarse; 4 includes the fourth/coarsest detail band.

### What the screenshot shows

The secondary-file name is shown above the Scales control. This screenshot uses the sample image as a control demonstration, not as evidence of extra detail.

### Capture differences

Different wavelengths, seeing or capture times may show different real structure. This tool merges detail; it does not automatically make the observations physically equivalent.

[Back to contents](#contents)

<a id="align-rgb"></a>

## Align RGB

**Colours > Align RGB**

Align the red and blue channels to green using the same registration approach as Derotate/Align. Green remains the reference and the canvas dimensions remain fixed.

<img src="images/align_rgb.png" alt="Align RGB interface" width="420">

### How to use

1. Open the RGB image and choose Align RGB. Keep Mask dim pixels enabled initially.
2. Start with the 25% brightness mask. It excludes the bottom part of each channel's own minimum-to-maximum perceptual brightness range during estimation.
3. Use shift-only alignment by disabling Derotate, or enable it when rotation between channels is expected. Set a realistic Max search angle.
4. Inspect coloured fringes on the limb and rings with preview on/off. Apply when the channels agree more closely.

### Calculated movement

While Preview on canvas is on, the Red and Blue lines show how each channel is moved to match green: dx and dy in pixels, then the rotation in degrees. Positive dx moves the channel right, positive dy moves it down and positive angles turn it counter-clockwise. The channel is rotated about the image centre and then shifted, so if the planet is off centre, dx and dy also make up for the movement the rotation causes. The rotation is 0.00° when Derotate is off.

The values belong to the preview on the canvas and update when it does. A weak match or a rotation that reaches Max search angle is noted below that channel's line; inspect the result closely and adjust the mask or search angle.

### Masking is for measurement

Dim pixels are ignored when estimating alignment; they are not removed from the resulting image.

### Seeing and glow

Soft or uneven glow can bias registration. Adjust the mask and inspect the sharp structures that should coincide.

### Workflows and batches

Align RGB is included in Current workflow, in the workflow saved with an image and in Apply Workflow to Image, and can be added as a step in Batch Processing. A step keeps the mask, Derotate and Max search angle settings, not the calculated movement: each image's channels are measured and aligned separately. The step keeps its place in the order, so if channels are misaligned, put it before sharpening. Align RGB needs colour images; a batch reports greyscale ones as failed. Calculated movement and match warnings are shown only in the Align RGB panel, so check a few results after a batch.

### Choosing the tool

Align RGB corrects channels within one image. RGB Compose builds a colour image from channel files; Derotate/Align registers separate frames.

[Back to contents](#contents)

<a id="colour-correction-matrix"></a>

## Colour Correction Matrix

**Colours > Colour Correction Matrix**

Correct colour using a 3-by-3 matrix in linear RGB. PT includes built-in presets for correcting the colours of most popular planetary imaging cameras, as well as your own saved presets.

<img src="images/matrix.png" alt="Colour Correction Matrix interface" width="420">

### How to use

1. Choose the built-in preset that matches your camera from Preset. If needed, use your own saved calibration or enter the nine matrix coefficients manually.
2. Use Reset to identity to return to no colour mixing: diagonal entries 1 and other entries 0.
3. Check the planet's colour and the per-channel histogram. Compare preview off before accepting.
4. Save a named preset for coefficients that you intend to reuse.

### Reading the matrix

The first row produces output red from input R, G and B. The second and third rows produce output green and blue. Off-diagonal values mix colour channels.

### Calibration matters

A matrix intended for one sensor or processing path is not automatically correct for another. Use a justified calibration rather than treating every preset as an artistic enhancement.

### Out-of-range values

Matrix coefficients can create negative values or highlights above 100%. Check the output statistics and clamp options before export.

[Back to contents](#contents)

<a id="curves"></a>

## Curves

**Colours > Curves**

Map input brightness to output brightness with an editable curve. The horizontal axis is input and the vertical axis output; the diagonal is unchanged tone mapping.

<img src="images/curves.png" alt="Curves interface" width="420">

### How to use

1. Choose Value or an individual colour channel. Alpha is available when the image has an alpha channel. Value is applied after the individual RGB curves.
2. Click to add points and drag them. Select a point to edit its Input and Output numerically as percentages from 0% to 100%; these coordinates do not reduce document bit depth.
3. Use Smooth or Freehand mode. Smooth/Corner changes the selected point type. Delete point or right-click removes a point; arrow keys move it and Shift increases the step.
4. Enable Pick a curve point from the image to sample a location on the canvas. The cursor becomes a crosshair for precise selection, then returns to normal after picking or cancelling. Reset channel or Reset all restores straight curves.

### Working space

Perceptual (sRGB) is the familiar tonal editing view. Linear light works directly with linear brightness. Changing the working space changes the interpretation of the curve.

### Readouts and histogram

When a colour is selected, its input/output ranges appear alongside the overall ranges. Log histogram changes count display, not pixels. Linear display may cap very tall sky peaks to reveal other tones.

### Editing aim

A restrained S-curve raises midtone contrast. Avoid flattening the curve across important brightness ranges or crushing faint features into black.

[Back to contents](#contents)

<a id="extract-component-and-invert"></a>

## Extract Component and Invert

**Colours > Extract Component**

Create a grayscale representation from a colour component, or choose Invert to invert the original colour image. The help beside the controls follows the selected component.

<img src="images/extract.png" alt="Extract Component and Invert interface" width="420">

### How to use

1. Choose Luminance (BT.709), OKLab luminance, Average, Red, Green, Blue, Cyan, Magenta or Yellow to view a grayscale component.
2. Compare different components to find useful brightness detail or to inspect a noisy colour channel.
3. Choose Invert as its own component when you want an inverted image. It is not a switch that modifies another component.
4. Accept to replace the current image appearance, or cancel to retain it. Use Save As to keep a separate exported copy.

### Component meanings

BT.709 is weighted linear RGB luminance. Average gives equal weight to R, G and B. OKLab luminance uses perceptual lightness. Cyan averages G and B, Magenta R and B, and Yellow R and G.

### Invert

For a colour image, Invert computes one minus each RGB channel and retains colour. It is different from extracting inverted grayscale luminance.

### Separate channel files

Use RGB Decompose to Files when you want all three channels written to disk in one operation.

[Back to contents](#contents)

<a id="levels"></a>

## Levels

**Colours > Levels**

Adjust black point, white point and midtones for Luminance or an individual RGB channel. Selecting a colour also shows its measured input/output ranges alongside the overall ranges.

<img src="images/levels.png" alt="Levels interface" width="420">

### How to use

1. Choose the channel. Adjust Input minimum and maximum to define the useful tonal range. The minimum always stays below the maximum: if you move one to or past the other, the other moves to stay 0.5% away. A typed limit takes effect when you press Enter, leave the box or click OK. Stretch sets the selected channel's input maximum to its measured peak.
2. Adjust Gamma for midtones: 1.00 is unchanged and values above 1 brighten midtones.
3. Set Output minimum and maximum to rescale or offset brightness. PT applies output mapping before input mapping and gamma, so recheck the combined result when changing both.
4. Use Auto Balance for an automatic RGB starting point, Reset for the current channel, or Reset all for every channel.
5. Clamp to 100% is on by default. Turn it off to retain highlights above 100% for further processing; this choice is saved with presets and batch steps.

### Auto Balance

Uses the 2% and 98% histogram percentiles for RGB input levels, then sets RGB output maxima to the highest input maximum, so the balanced image keeps the brightness of its brightest colour. It does not change the Luminance settings.

### Channel spaces

Luminance uses OKLab lightness with proportional RGB scaling. RGB adjustments work in perceptual sRGB values. The separate readouts are measured linear percentages, so do not equate them directly with every encoded control value.

### Preserve faint features

Raising the input black point can erase low-level moons or sky structure. Avoid relying on automatic limits without checking those areas.

[Back to contents](#contents)

<a id="saturation-and-vibrance"></a>

## Saturation and Vibrance

**Colours > Saturation & Vibrance**

Adjust colour strength in OKLab. Both controls use 1.00 as the unchanged value. The two controls affect chroma differently.

<img src="images/saturation.png" alt="Saturation and Vibrance interface" width="420">

### How to use

1. Increase Saturation gently to strengthen colour overall, or lower it to reduce colour strength.
2. Use Vibrance to favour low-chroma areas more than already-saturated colours. Compare whether this gives a more natural result than Saturation alone.
3. Use Reset to restore both controls to 1.00. Check the image, histogram and output ranges before accepting.

### Neutral reference

Choose a familiar, well-exposed region of the planet as a visual reference. Excessive boosts can accentuate colour noise, atmospheric fringes and processing artifacts.

### Clipping

Strong colour changes can send individual channels out of range even when the overall image does not appear very bright. The clamp options can rescale the result, but they are not a substitute for checking colour balance.

### Tool order

Colour changes after sharpening and denoising may be easier to judge. Revisit them after a major Levels or Curves adjustment.

[Back to contents](#contents)

<a id="stretch-contrast-oklab"></a>

## Stretch Contrast OKLab

**Colours > Stretch Contrast OKLab**

Scale brightness through OKLab lightness while keeping RGB proportions. This is a quick overall brightness stretch, with one control: Stretch to.

<img src="images/stretch.png" alt="Stretch Contrast OKLab interface" width="420">

### How to use

1. Choose the desired target peak with Stretch to. 100% uses the full range; lower values target a lower peak.
2. Compare the preview with the original. Check that the chosen level does not make the planet or rings appear too harsh.
3. Accept the result, or use Levels/Curves instead if you need channel balance or a more selective tonal mapping.

### Lower targets

A target below the existing peak can contract brightness rather than brighten the image. A target of 0% produces black.

### Not a full tone editor

This control does not offer independent shadow, midtone and highlight shaping. Use Curves for local tonal control and Levels for black/white points and gamma.

### Histogram

The histogram display can be switched between perceptual and linear encoding where offered. This changes the display of counts, not the stored image.

[Back to contents](#contents)

<a id="rgb-compose-from-files"></a>

## RGB Compose from Files

**Colours > RGB Compose from Files**

Combine two or three channel images into a colour image. Files can come from different directories, and channel assignment is guessed from names such as saturn_R or saturn-red.

<img src="images/compose.png" alt="RGB Compose from Files interface" width="760">

*Controls shown with the introductory line cropped from the figure.*

### How to use

1. Use Add files to collect candidate files, or use the Add/Change button beside each Red, Green and Blue row.
2. Check every assignment. The filename guess is a convenience, not a guarantee. Use Clear to remove an incorrect assignment.
3. Enable Align channels if the captured channels need shift alignment. It uses the shared alignment method with a 25% brightness mask.
4. Confirm with OK, inspect the composed result and save it with Save As.

### Inputs

Use channel images of matching dimensions. With only two channels, PT synthesizes the missing channel; this is an approximation, not an additional captured observation.

### Example screenshot

The three named sample files were decomposed from the example Saturn image for this manual. A real workflow may use separate filtered captures.

### Further alignment

The Compose option is shift-only. Use Align RGB afterwards for adjustable masking and rotation when required.

[Back to contents](#contents)

<a id="rgb-decompose-to-files"></a>

## RGB Decompose to Files

**Colours > RGB Decompose to Files**

Save the current colour image's red, green and blue components as three separate files without replacing the open image.

<img src="images/save.png" alt="RGB Decompose to Files interface" width="760">

### How to use

1. Open the colour image and choose RGB Decompose to Files.
2. Choose an output folder, base filename, format and bit depth in the save dialog. The base filename starts as the image's name.
3. PT appends -red, -green and -blue before the extension. For example, saturn.png produces saturn-red.png, saturn-green.png and saturn-blue.png.
4. PT asks before overwriting only if one of those three files already exists. Choosing the original image's name is safe: that file is not replaced.

### Choose precision deliberately

Use TIFF float32 or a 16-bit format for channel files that will be processed or recomposed. Avoid JPEG when preserving channel detail matters.

### Picker screenshot

This is the shared save dialog used for image export. The decomposition command uses your chosen base name to create three outputs rather than a single image.

### Related operations

Extract Component changes the current image appearance to one component. RGB Compose from Files combines channel files back into a colour document.

[Back to contents](#contents)

<a id="caption"></a>

## Caption

**Tools > Caption**

<img src="images/caption.png" alt="Caption controls with system font, 12 pixel size, position, colour and border" width="420">

Add freeform text to the current image. Enter multiple lines with Enter; long lines wrap within the border. Choose Top left, Top centre, Top right, Bottom left, Bottom centre or Bottom right.

Select an installed system font and its size in image pixels, defaulting to 12 pixels. Bold, Underline and Italic can be combined. Text colour lists standard named web colours with colour swatches and hexadecimal values.

After OK, PT remembers the caption text, position, font, size, styles, colour, border and preview setting for next time, including after restarting. Cancel keeps the previously saved settings.

To keep several captions, such as a signature line or a per-target layout, use the Preset row at the top: Save… stores the text, position, font, size, styles, colour and border under a name, choosing the name from the list loads them, and Delete removes the selected one. Default resets to a fresh caption. Editing any setting after loading a preset switches the list back to (None) without changing the saved preset. A saved border is limited to what fits the current image.

Border sets the distance in pixels between the visible text and the selected image edges. Centre positions keep the text horizontally centred while respecting the side borders. Font size and border are independent of canvas zoom. If the caption cannot fit, reduce its size, border or number of lines; OK remains unavailable until it fits.

Preview on canvas compares the caption with the original, and you can zoom and pan the image while the Caption window is open. OK adds the caption to the image; Cancel leaves the image unchanged. Undo Caption removes it. A coloured caption converts a grayscale image to RGB; neutral text keeps it grayscale. Undo also restores the original colour mode. Add captions near the end of processing, before saving the final image.

[Back to contents](#contents)

<a id="derotate-align"></a>

## Derotate/Align

**Tools > Derotate/Align**

Register a set of still images to a chosen reference using translation and optional rotation. This corrects frame geometry; it does not undo planetary surface rotation in longitude.

<img src="images/align.png" alt="Derotate/Align interface" width="760">

*Controls shown with the introductory line cropped from the figure.*

### How to use

1. Add files or folders, select a representative sharp frame and click Set as reference. Remove unsuitable inputs before estimating.
2. Keep Mask dim pixels on, with Brightness mask at 25% initially. Enable Derotate only if relative image rotation needs correction; set a realistic Max search angle.
3. Click Estimate and inspect the angle, dx, dy, score and status for each row. Widen table columns by dragging their dividers; double-click to fit.
4. Choose the output Folder, Filename suffix and Output depth. Keep Subpixel alignment enabled for fractional shifts. Click Run to write aligned copies.

### Mask definition

The threshold is minimum + percentage x (maximum - minimum), measured separately for each image in perceptual brightness. It excludes faint glow from measurement without deleting those pixels from the output.

### Inspect warnings

A solution at the search limit deserves review. Change the reference, mask or allowed rotation and estimate again if the planet or rings are visibly misplaced.

### While it runs

Estimate and Run cannot be cancelled. Until they finish, the file list and the match and output settings are locked, and the window cannot be closed. If Run stops with an error, the estimates are kept, so you can fix the problem and click Run again without repeating Estimate.

### Canvas and purpose

Different-sized inputs are centred on a canvas that fits the largest. This tool is not WinJUPOS central-meridian derotation and does not use observer location or sky coordinates.

[Back to contents](#contents)

<a id="correct-optical-aberrations"></a>

## Correct Optical Aberrations

**Tools > Correct Optical Aberrations**

<img src="images/optical.png" alt="Correct Optical Aberrations measuring 15% coma and 7% trefoil from four moons" width="420">

Use the moons in the image as its own point spread function and correct the aberrations they show. A moon such as Tethys, Dione or Rhea is only 1-2.5 pixels across at typical image scales, so the shape of its blurred image is the telescope and seeing blur of the whole frame. Two aberrations are measured and corrected:

- **Coma/collimation**: a one-sided, comet-like tail, for example from miscollimation.
- **Trefoil**: a three-lobed, triangular moon, for example from pinched optics. On an SCT, miscollimation gives an unbalanced trefoil with brighter wings towards the coma rather than a single tail, so correct Trefoil together with Coma/collimation there.

Coma and trefoil displace light rather than spread it, so their correction moves the light back and amplifies no noise. How far out the light is moved follows the longest one-sided flare among the moons, so a long collimation tail is corrected out to its tip. A narrow tail is partly two-sided as well; that part remains as a faint streak through the moon, because moving light cannot gather it back.

Astigmatism, an elongated moon, is not corrected. Boosting detail along the long axis amplified noise that later sharpening raised further, and the sharpened result was worse than without it; leave the elongation to the usual sharpening.

### What it needs

Apply the correction to the raw stacked image, straight from the stacker, with at least one small moon in the frame:

- **The raw stack.** Every later step changes the moons' shape. Sharpening adds wavelet ringing around them, which the tool would read as part of the blur, deepen and amplify along with the noise. Moon Enhance, denoising, deglow and clamping alter the moons' cores and halos. Run it first, before any other processing; cropping beforehand is fine.
- **A small moon.** The moon is the measurement. Without one in the frame, use a PSF saved from another capture or a nearby star; see [Planets without a moon](#planets-without-a-moon). Tethys, Dione, Rhea or Enceladus suit Saturn. A large, resolved moon such as Titan, or Jupiter's Galilean moons, is bigger than the blur and gives a wrong correction. The moon must be bright enough to stand clear of the noise, unclipped and away from the planet's glow. Several moons are better than one.

### How to use

1. Open the raw stack, with at least one small moon in the frame; see What it needs above.
2. The suitable moons are chosen automatically and circled. Click moons on the image to enable or disable them; see Choosing moons below. Press Enhance to show faint moons. Shift-drag pans the image. The panel shows the moons' measured size, elongation and angle, the strength of each aberration, and the moon before and after correction.
3. Leave Coma/collimation and Trefoil ticked to correct everything measured, or untick either you do not want corrected. Correcting an aberration measured below 5% is not recommended: at that strength it is hard to tell from noise and the moons' own shape, correcting it gains little, and it introduces other artefacts such as ringing.
4. Leave Protect background on, so the sky's noise is left alone.
5. Compare the limb and ring edges with Show difference, then sharpen as usual; Wavelet Sharpen Auto chooses suitable, usually lower, amounts for the corrected image.

### Choosing moons

The panel starts by combining every suitable moon: bright, compact, away from other moons, not clipped and away from the planet's glow. Combining moons measures the blur with more signal. A moon on the planet's glow is measured unreliably and its correction can leave rings around the planet, so enable one only if no other moon is available. A resolved disc such as Titan, or Jupiter's large moons, is larger than the blur and would give a wrong correction; the automatic choice avoids it when smaller moons are present, or weights it least.

Click a circled moon to disable it, or any other moon to enable it; the enabled moons are measured and combined with equal weight. Enhance, beside Show difference, shows the image as OKLab lightness, as in [Moon Enhance](#enhance-view), so faint moons stand out from the sky. A click finds a moon as Moon Enhance's Select does: the strongest moon-sized source within about 20 pixels, passing over the planet, ring glow and noise; a faint moon on strong glow is found when clicked squarely. Any moon chosen automatically can always be enabled. If moons are close together, drag a box around the one you want. If nothing is found there, the panel says so. To return to the automatic choice, close the panel and open it again.

### Aberrations that vary across the field

Trefoil and collimation coma are usually the same across the frame, and the moons agree. Off-axis coma grows and turns away from the optical centre, so moons on different sides of the planet disagree and none of them shows the planet's own blur. The panel warns when the moons disagree on an aberration; untick it, or click away all but the moon nearest the planet.

Two moons close together can also look like coma: check the moons at 100% zoom when one shows a strong tail.

<a id="planets-without-a-moon"></a>

### Planets without a moon

A capture with no moon in the frame, such as a lone Mars, or a Jupiter with its moons out of the frame or too large, can be corrected with a PSF measured on another capture: a planet with small moons, or a nearby star. Coma, collimation and trefoil belong to the telescope, so they stay the same from one capture to the next until the optics are touched.

1. Open a raw stack from the same session and equipment that has small moons, or a stack of a nearby star, and open Correct Optical Aberrations. The star is measured exactly as a moon is.
2. Choose the moons or star as usual, and click **Save PSF…**. The file (.ptpsf) holds the luminance measurement and, for a colour image, each colour channel's.
3. Open the capture without a moon, open Correct Optical Aberrations and click **Load PSF…**. The panel shows where the PSF came from, its measured strengths, and the saved PSF before and after correction. Choose which aberrations to correct as usual.

Both captures need the same telescope, camera, Barlow or focal reducer, and camera angle, and neither may be resized or drizzled: the PSF is measured in pixels and its direction on the sensor. Re-collimating, or rotating the camera, needs a new measurement. A planet stack's blur includes the seeing during that capture, so a PSF from the same night suits it best.

For a star, slew to one close to the planet, so it is seen through a similar depth of atmosphere, without a meridian flip or touching the focuser, and capture and stack it the same way as the planet. Choose one bright enough to stand clear of the noise, and set the exposure or gain so its core is not clipped. Stack it on the star itself, with no drizzle or resizing.

The panel has no presets; the PSF file is how a measurement is kept. The loaded PSF is kept with the workflow, so a batch, Current workflow or a saved .ptbatch workflow corrects every image with it. Click a moon to measure the image's own moons again.

### Colour images

With Measure each colour channel enabled, red, green and blue are each corrected with their own measurement of the same moons. A channel too faint to measure uses the luminance measurement.

### Batches

Until a moon is clicked, each image's moons are chosen again in a batch (the step editor's Auto-select moons); with a loaded PSF, every image uses it, and the step editor can untick it. The step editor's OK is available only when the step has something to use: its saved PSF, Auto-select moons or clicked moons. Once moons are clicked, each is followed to the nearest moon within 30 pixels, so moons drifting between frames of a series are still found; the step editor lists their positions. An image without a usable moon is reported as failed.

### Limits

The moons are assumed to be point sources. Stackers usually align the planet locally but not the moons, yet on test stacks the moons' blur still matched the planet's closely. The moons' faint halos are not used: the planet is around 1000 times brighter, so errors in a measured halo would show as rings around the limb.

[Back to contents](#contents)

<a id="animate-and-motion-interpolation"></a>

## Animate and motion interpolation

**Tools > Animate**

Create GIF, animated PNG, WebP or MP4 from a sequence of still images. Align and finish the inputs first so brightness or position changes do not dominate the animation.

<img src="images/animate.png" alt="Animate and motion interpolation interface" width="760">

### How to use

1. Add files/folders and review the list; select one or more rows and click Remove, or press Delete, to take files out. Without interpolation, inputs are initially sorted by filename; use Move up/down to adjust the sequence.
2. Set Frame rate for playback speed and choose Back and forth if you want the sequence to return in reverse without repeating its endpoints.
3. For missing times, enable Generate frames with motion interpolation. Confirm the Captured and Rounded UTC columns and choose Frame interval, normally 1 minute.
4. Choose a format and output path, then Run. Frame rate and interpolation settings are remembered.

### Timestamps

WinJUPOS and PVOL names are supported. Examples: 2026-09-11-1506_4-CK.png means 15:06:24 UTC; s2026-09-11_15-06-24_rgb_ck.png includes seconds directly.

### Rounding

Capture times round to the nearest interval, with halfway rounded up. Duplicate rounded times need a smaller interval or a file removed. Interpolation sorts by capture time, not your manual list order.

### Time versus playback

Frame interval is observation time between generated frames. Frame rate is playback speed. Interpolated frames are estimates, not additional observations.

### Output quality

WebP quality defaults to 99, which looks close to lossless while keeping files small; 100 is lossless and much larger. Lower values reduce quality and size further. Some websites re-encode uploaded animations, which can change how they appear.

MP4 CRF 0 is lossless for the converted 8-bit RGB animation frames; higher values reduce quality and size. It does not retain the original 16/32-bit precision. Playback needs H.264 RGB support. GIF has its own quality presets; bundled FFmpeg handles MP4 and interpolation.

[Back to contents](#contents)

<a id="batch-processing"></a>

## Batch Processing

**File > Batch Processing**

Apply an ordered pipeline to many images and write processed copies. Batch runs the filter steps in sequence for each input; it does not modify the open canvas document.

<img src="images/batch.png" alt="Batch Processing interface" width="760">

### How to use

1. Add files from any folders or Add folder. Set Include subfolders as needed and review the displayed input list. Remove unwanted files.
2. Choose a Filter and Preset, then Add it to the pipeline. Edit changes its parameters; drag a step, or use Up/Down, to change the processing order; Remove, or the Delete key with the pipeline list selected, deletes the selected step. Alternatively, Current workflow fills the pipeline with the edits applied to the open image, in order.
3. Place FFT Denoise after sharpening. Choose Auto in its batch editor, or use an Auto preset, to recalculate the denoise curve for every image after earlier steps.
4. Set output folder, filename suffix, depth and optional Preserve subfolder structure. Save workflow to reuse the pipeline and output options, then Run batch.

### Current workflow

Process one image interactively, then click Current workflow to repeat the same steps on the batch with the same settings. It follows Undo and Redo, so undone edits are left out. Edits without a batch filter, such as Caption, Merge Wavelet Detail or flipped rotations, are skipped and listed. PT asks before replacing existing pipeline steps. FFT Denoise, Wavelet Sharpen and Adaptive Deconvolution applied with Auto still pressed stay in Auto mode, recalculating for each image; Correct Optical Aberrations with no moon clicked chooses each image's own moons.

<a id="apply-workflow-to-image"></a>

### Apply Workflow to Image

**File > Apply Workflow to Image** runs a saved .ptbatch workflow on the open image instead of a folder: choose the file and its steps are applied in order, each as its own edit, so the image updates step by step and Undo takes them back one at a time. Steps with Auto search their amounts for this image. Cancel stops after the step in progress, which is discarded; the steps already finished stay applied. If a step fails, the run stops there and says which. A workflow saved with Save Workflow With Image repeats that image's edits on another one.

### Workflows and presets

A .ptbatch workflow describes a pipeline and output options. It is different from a single-tool preset. Load workflow restores the saved configuration; check the current inputs and destination before running. Saving an image with Save Workflow With Image writes one beside it.

### While a batch runs

The inputs, pipeline and output settings are locked, and the window cannot be closed until the batch finishes or is cancelled. Cancel stops after the step in progress, including any Auto search it is running. The image being processed is discarded unless PT is already saving it, and images already written are kept. PT then reports how many images were processed before it stopped.

### Auto versus manual

FFT Denoise Auto recalculates per image. Manually adjusted curves are fixed values. Wavelet Sharpen and Adaptive Deconvolution also offer batch Auto parameters; inspect their target constraints. An edit accepted with Auto still pressed imports as Auto through Last values or Current workflow; one adjusted after Auto imports its fixed values.

### Safe validation

First run a small representative subset and inspect sharp, soft and noisy frames. A good setting on one image may fail on another. Check the proposed output names and any overwrite prompts.

### Remembered choices

Input/output directories and output-depth preferences persist; the output folder picker starts in the last input directory. The Last preset of every batch filter holds the settings most recently applied interactively, including Scale, Rotate and Crop, so new steps start from them. A crop made with Autocrop is repeated as an Autocrop for each image. The available pipeline filters are listed in the Filter selector; not every interactive menu command is a batch filter.

[Back to contents](#contents)

<a id="view-help-and-updates"></a>

## View, help and updates

**View / Help**

Use view controls to inspect pixels and Help to identify the running version or check for a newer published release.

<img src="images/about.png" alt="About Planetary Tools showing version 1.6.0" width="400">

<img src="images/updates.png" alt="Update check displaying a network connection error" width="550">

*The failed network check shown here does not establish whether a newer release is available.*

<img src="images/menu_view.png" alt="View menu with zoom, actual size and fit to window commands" width="320">

<img src="images/menu_help.png" alt="Help menu with the startup update check enabled" width="320">

### How to use

1. Use the toolbar's 100% button or View > Actual Size (100%) (Ctrl+0) for one image pixel per canvas pixel, and the toolbar's Fit button or View > Fit to Window to see the whole image. Zoom In and Zoom Out are display changes and do not resize the image.
2. Open Help > About Planetary Tools to see the version and author information.
3. Choose Help > Check for Updates to query GitHub releases. If a newer version is found, View Release opens its download page.
4. Check for Updates at Startup, enabled by default, checks quietly each time PT starts and shows the update window only when a newer release is available. Untick it to stop the automatic check.
5. If checking fails, check network access and try again later. A failed request does not establish that the installed version is current.

### Manual build identification

This manual covers application build 1bfeee6, labelled 1.6.0. Changes since the 1.5.4 manual include:

- Most number boxes in the tools and batch step settings have a slider. The mouse wheel no longer changes a slider, a number box you have not clicked in, or a drop-down list in a docked tool panel. The Curves Input and Output boxes are unchanged. See [Sliders and number boxes](#sliders-and-number-boxes).
- Align RGB shows how far red and blue are moved and rotated, with any match warnings, and is included in workflows and batches.
- Scale Image offers Linear, Cubic and Lanczos interpolation, with advice on which to use.
- Adaptive Deconvolution is limited to 100. Presets and batch steps saved with a larger amount are applied at 100.
- A batch can be cancelled. While a batch, or Derotate/Align's Estimate or Run, is working, its settings are locked.
- You can zoom and pan the image while Caption or Rotate Image is open.
- The FFT Denoise graph runs to 200%, so the feather end can be dragged further.
- The histogram's colours are easier to tell apart, and Align RGB and Extract Component show output levels.
- Levels keeps Input minimum below Input maximum, and a typed limit takes effect once it is entered.
- Remove or the Delete key takes the selected rows out of file lists. Saving over or deleting a preset asks first.
- The main window lays out correctly again after a panel is dragged out, and on Wayland the pointer no longer keeps the wrong shape afterwards.
- Many tools, previews, alignment, animation and batch Auto are optimised for speed.

1.5.4 added, since the 1.5.3 manual:

- Wavelet Sharpen Auto meets Target noise and Target contrast together, raising Fine again when a coarser slider takes over part of the sharpening, and searches in fewer trials; an image already noisier than Target noise is left unsharpened. See [How Auto chooses amounts](#how-auto-chooses-amounts).
- Adaptive Deconvolution Auto finds the same amount in fewer trials.
- The pointer shows an hourglass while PT works on something that cannot be cancelled, such as opening or saving an image or applying a tool. The window keeps redrawing while an image loads or saves.
- Correct Optical Aberrations has Enhance, showing the image as OKLab lightness so faint moons stand out.

1.5.3 added, since the 1.5.2 manual:

- Edit > Copy Image and Paste Image move images through the system clipboard.
- Clicking a pressed Auto in Wavelet Sharpen or Adaptive Deconvolution releases it and keeps the amounts it found.
- Moon Enhance: Enhance shows the image as OKLab lightness to reveal faint moons, and Select lets you click the moons to brighten, including a faint moon beside the rings.
- Correct Optical Aberrations: click moons on the image to enable or disable them; the Auto-select moons checkbox is gone from the panel.

1.5.2 added, since the 1.5.0 manual:

- Correct Optical Aberrations can save and load a PSF, so a planet without a moon can be corrected with a measurement from another capture or a nearby star. The panel no longer has presets.
- Each RGB channel is unavailable while Luminance is ticked in Wavelet Sharpen and Adaptive Deconvolution.
- Levels: Luminance settings near their defaults no longer dim a strongly coloured image, and Luminance output max sets the peak lightness.
- Levels Auto Balance balances to the brightest colour rather than the faintest, including when a channel already spans 0-100%.
- The preview updates 0.3 s after the last change, rather than 0.5 s.
- RGB Decompose to Files starts with the image's name and asks only about replacing the channel files.

1.5.0 added, since the 1.4.0 manual:

- Tools > Correct Optical Aberrations, which uses the moons to correct coma and trefoil.
- Save Workflow With Image, which writes a .ptbatch beside the saved image, and asks before replacing one.
- File > Apply Workflow to Image.
- The Each RGB channel option for Wavelet Sharpen and Adaptive Deconvolution Auto.
- Auto in those two tools now stays pressed and carries into batch steps.
- Caption presets.
- Max moons now starts at 4.
- FFT Denoise feather widths up to 200%.
- Compact panel readouts, with tall panels scrolling in the dock.

Development builds can include changes not yet in a published release.

### Updating

Neither check silently replaces the executable. Download the appropriate binary for your operating system and keep your images and presets.

### Dock layout

See [The PT workspace](#the-pt-workspace) for undocking, resizing, remembered panel sizes and reattaching controls.

[Back to contents](#contents)

<a id="a-practical-processing-sequence"></a>

## A practical processing sequence

**Workflow and troubleshooting**

Use this sequence as a starting structure, and compare each change at useful image scale. The final section below gives the author's usual sharpening settings for one-shot colour images.

<img src="images/crop_canvas.png" alt="A practical processing sequence interface" width="760">

### How to use

1. Open a stacked image and save a working copy. Crop or orient it as required, preserving faint objects you want to keep.
2. Correct channel misregistration with Align RGB if needed.
3. Process the image in the suggested workflow order below, skipping steps the capture does not need. Inspect the limb, ring edges, belts and tiny moons before accepting each step.
4. Add a Caption if desired and export at the needed precision. To apply the same steps to other images, use Current workflow in Batch Processing.

### Suggested workflow order

1. Correct Optical Aberrations, on the raw stack with at least one small moon in the frame, if the moons show coma or trefoil above 5%.
2. Wavelet Sharpen.
3. Adaptive Deconvolution.
4. Moon Enhance.
5. FFT Denoise or Wavelet Denoise.
6. Deglow.
7. Colour Correction Matrix, using the preset for your sensor.
8. Levels or Curves.
9. Saturation & Vibrance.
10. Stretch Contrast OKLab.

Optical correction and sharpening come first, so that denoising can remove the noise it amplifies. Colour and tonal adjustments follow once the detail is final, and Stretch Contrast sets the final brightness.

### Ringing or soft detail

Reduce sharpening, revise the denoise Start/Feather/Curve, and compare the Show difference view. Do not chase the lowest noise score.

### Misalignment

Try a sharper reference, the default 25% min/max brightness mask, and shift-only registration where rotation is unnecessary. Inspect every result in a sequence.

### Missing moon or clipped highlight

Check crop bounds, Moon Enhance margin, sensitivity and Max moons, and tone/clamp settings. Use Undo to locate the operation that caused the change.

### Source and revision

Revised 30 November 2026 for application build 1bfeee6. The author's camera-preset and sharpening guidance is retained; examples are starting points to adjust for each capture.

[Back to contents](#contents)

<a id="authors-sharpening-workflow"></a>

## The author's sharpening workflow

The author's normal process for one-shot colour images corrects optical aberrations on the raw stack, then uses Wavelet Sharpen, followed by deconvolution. Choose the deconvolution mode according to whether the image will be derotated in WinJUPOS or finished as a single stack.

### Suggested process

1. First, on the raw stack, open Correct Optical Aberrations and leave the moons it chooses. It needs at least one small moon in the frame; without one, skip this step. Tick Coma/collimation and Trefoil only if each registers above 5%, and untick any that does not. If neither does, cancel and leave the image uncorrected. See [Correct Optical Aberrations](#correct-optical-aberrations).
2. In Wavelet Sharpen, set Target noise to 3-6 and Target contrast to 25. On one-shot colour images, tick Each RGB channel so that Auto searches each colour channel separately, unless using Luminance mode for a poorer capture (step 5). Then press Auto. Choose a noise level appropriate to the capture quality.
3. In Adaptive Deconvolution, set Target noise 0.5-1.0 higher than the Wavelet Sharpen target, set Target contrast to 15 and press Auto. For example, a wavelet target of 4 becomes 4.5-5 for deconvolution.
4. For images intended for WinJUPOS derotation, leave Contrast Adaptive off. For a single stack being finished as the final image, turn Contrast Adaptive on. Adaptive mode is often best saved for this finalising sharpening step.
5. For poorer-quality captures, use Luminance (BT.709) mode in the sharpening tools. During final post-processing, set Vibrance to 1.15-1.3 to restore saturation.

### Why aberrations are corrected first

Correcting coma and trefoil moves light back into place rather than amplifying detail, so it adds no noise, and Wavelet Sharpen Auto then usually needs lower amounts. Below 5% the measurement is hard to tell from noise and the moons' own shape, and correcting it gains little while adding ringing.

### Contrast targets for the two stages

This workflow uses a contrast target of 25 for Wavelet Sharpen and 15 for Adaptive Deconvolution. The higher 30-40 wavelet contrast range is for Wavelet Sharpen used as the sole sharpening endpoint.

### Adjust to the capture

These are the author's usual starting ranges. Inspect grain, the limb, rings and small moons at 100% zoom, and reduce sharpening if the result becomes harsh.

[Back to contents](#contents)
