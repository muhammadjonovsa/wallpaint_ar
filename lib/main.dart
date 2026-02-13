import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cams = await availableCameras();
  final back = cams.firstWhere(
    (c) => c.lensDirection == CameraLensDirection.back,
    orElse: () => cams.first,
  );
  runApp(WallPaintAIApp(camera: back));
}

class WallPaintAIApp extends StatelessWidget {
  final CameraDescription camera;
  const WallPaintAIApp({super.key, required this.camera});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: "WallPaint AI",
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        colorSchemeSeed: const Color(0xFF6366F1),
      ),
      home: WallPaintAIHome(camera: camera),
    );
  }
}

class WallPaintAIHome extends StatefulWidget {
  final CameraDescription camera;
  const WallPaintAIHome({super.key, required this.camera});

  @override
  State<WallPaintAIHome> createState() => _WallPaintAIHomeState();
}

class _WallPaintAIHomeState extends State<WallPaintAIHome> {
  late final CameraController _cam;
  Interpreter? _interpreter;

  int _inW = 0, _inH = 0, _inC = 3;
  int _outW = 0, _outH = 0, _outDepth = 1;
  TensorType _inType = TensorType.float32;
  TensorType _outType = TensorType.uint8;

  Color _paintColor = const Color(0xFF22C55E);
  double _opacity = 0.55;
  bool _overlayOn = true;
  bool _freeze = false;
  final double _wallThreshold = 0.5;
  final int _targetFps = 5;
  bool _busy = false;
  DateTime _lastRun = DateTime.fromMillisecondsSinceEpoch(0);

  final int _wallClassId = 0;
  ui.Image? _overlayImage;

  final List<Color> _swatches = const [
    Color(0xFFEF4444), Color(0xFFF97316), Color(0xFFEAB308),
    Color(0xFF22C55E), Color(0xFF06B6D4), Color(0xFF3B82F6),
    Color(0xFF6366F1), Color(0xFFA855F7), Color(0xFFEC4899),
    Color(0xFFFFFFFF), Color(0xFF111827),
  ];

  @override
  void initState() {
    super.initState();
    _cam = CameraController(
      widget.camera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );
    _initAll();
  }

  Future<void> _initAll() async {
    try {
      await _cam.initialize();
      await _loadModel();
      await _startStream();
      if (mounted) setState(() {});
    } catch (e) {
      debugPrint("Init error: $e");
    }
  }

  Future<void> _loadModel() async {
    final options = InterpreterOptions()..threads = 2;
    _interpreter = await Interpreter.fromAsset(
      'assets/models/deeplabv3_ade20k.tflite',
      options: options,
    );

    final inTensor = _interpreter!.getInputTensor(0);
    _inType = inTensor.type;
    _inH = inTensor.shape[1];
    _inW = inTensor.shape[2];
    _inC = inTensor.shape[3];

    final outTensor = _interpreter!.getOutputTensor(0);
    _outType = outTensor.type;
    _outH = outTensor.shape[1];
    _outW = outTensor.shape[2];
    _outDepth = outTensor.shape.length >= 4 ? outTensor.shape[3] : 1;
  }

  Future<void> _startStream() async {
    await _cam.startImageStream((image) async {
      if (_freeze || _busy || _interpreter == null) return;

      final now = DateTime.now();
      if (now.difference(_lastRun).inMilliseconds < (1000 / _targetFps)) return;

      _busy = true;
      _lastRun = now;
      try {
        await _runInference(image);
      } catch (e) {
        debugPrint("Inference error: $e");
      } finally {
        _busy = false;
      }
    });
  }

  Future<void> _runInference(CameraImage img) async {
    final rgb = _yuv420ToRgb(img);
    final inputRgb = _resizeRgbNearest(rgb, img.width, img.height, _inW, _inH);

    dynamic input;
    if (_inType == TensorType.float32) {
      final floatInput = Float32List(_inW * _inH * _inC);
      for (int i = 0; i < floatInput.length; i++) {
        floatInput[i] = inputRgb[i] / 255.0;
      }
      input = floatInput.reshape([1, _inH, _inW, _inC]);
    } else {
      input = inputRgb.reshape([1, _inH, _inW, _inC]);
    }

    final outputShape = _interpreter!.getOutputTensor(0).shape;
    final output = _outType == TensorType.float32 
        ? Float32List(outputShape.reduce((a, b) => a * b)).reshape(outputShape)
        : Uint8List(outputShape.reduce((a, b) => a * b)).reshape(outputShape);

    _interpreter!.run(input, output);

    List<int> classIds = Int32List(_outW * _outH);

    if (_outDepth == 1) {
      final flatOutput = (output as Iterable).cast<num>().toList();
      for (int i = 0; i < classIds.length; i++) {
        classIds[i] = flatOutput[i].toInt();
      }
    } else {
      final flatOutput = (output as Iterable).expand((e) => (e as Iterable).expand((e2) => (e2 as Iterable).cast<num>())).toList();
      for (int i = 0; i < _outW * _outH; i++) {
        int bestC = 0; double bestV = -1.0;
        for (int c = 0; c < _outDepth; c++) {
          final v = flatOutput[i * _outDepth + c].toDouble();
          if (v > bestV) { bestV = v; bestC = c; }
        }
        classIds[i] = (bestC == _wallClassId && bestV > _wallThreshold) ? _wallClassId : -1;
      }
    }

    await _buildOverlayFromClassIds(classIds, _outW, _outH);
  }

  Future<void> _buildOverlayFromClassIds(List<int> classIds, int w, int h) async {
    final rgba = Uint8List(w * h * 4);
    final aBase = (_opacity * 255).toInt().clamp(0, 255);
    final r = (_paintColor.r * 255).round().clamp(0, 255);
    final g = (_paintColor.g * 255).round().clamp(0, 255);
    final b = (_paintColor.b * 255).round().clamp(0, 255);

    for (int i = 0; i < w * h; i++) {
      final isWall = classIds[i] == _wallClassId;
      final o = i * 4;
      if (isWall) {
        rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = aBase;
      }
    }

    final completer = Completer<ui.Image>();
    ui.decodeImageFromPixels(rgba, w, h, ui.PixelFormat.rgba8888, (img) => completer.complete(img));
    final img = await completer.future;

    if (mounted) setState(() => _overlayImage = img);
  }

  @override
  void dispose() {
    _cam.dispose();
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!_cam.value.isInitialized) return const Scaffold(body: Center(child: CircularProgressIndicator()));

    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                children: [
                  Container(width: 40, height: 40, decoration: BoxDecoration(color: _paintColor, borderRadius: BorderRadius.circular(8))),
                  const SizedBox(width: 12),
                  const Text("WallPaint AI", style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                  const Spacer(),
                  IconButton(onPressed: () => setState(() => _overlayOn = !_overlayOn), icon: Icon(_overlayOn ? Icons.visibility : Icons.visibility_off)),
                  IconButton(onPressed: () => setState(() => _freeze = !_freeze), icon: Icon(_freeze ? Icons.play_arrow : Icons.pause)),
                ],
              ),
            ),
            Expanded(
              child: Stack(
                fit: StackFit.expand,
                children: [
                  CameraPreview(_cam),
                  if (_overlayOn && _overlayImage != null)
                    FittedBox(fit: BoxFit.cover, child: SizedBox(width: _outW.toDouble(), height: _outH.toDouble(), child: RawImage(image: _overlayImage, filterQuality: FilterQuality.low))),
                ],
              ),
            ),
            Container(
              padding: const EdgeInsets.all(16),
              child: Column(
                children: [
                  SizedBox(
                    height: 45,
                    child: ListView.separated(
                      scrollDirection: Axis.horizontal,
                      itemCount: _swatches.length,
                      separatorBuilder: (_, __) => const SizedBox(width: 8),
                      itemBuilder: (context, i) => GestureDetector(
                        onTap: () => setState(() => _paintColor = _swatches[i]),
                        child: CircleAvatar(backgroundColor: _swatches[i], radius: 20, child: _paintColor == _swatches[i] ? const Icon(Icons.check, color: Colors.black) : null),
                      ),
                    ),
                  ),
                  Slider(value: _opacity, min: 0.1, max: 0.9, onChanged: (v) => setState(() => _opacity = v)),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

Uint8List _yuv420ToRgb(CameraImage image) {
  final int w = image.width, h = image.height;
  final out = Uint8List(w * h * 3);
  final yPlane = image.planes[0], uPlane = image.planes[1], vPlane = image.planes[2];
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      final int yIdx = y * yPlane.bytesPerRow + x;
      final int uvIdx = (y >> 1) * uPlane.bytesPerRow + (x >> 1) * (uPlane.bytesPerPixel ?? 1);
      final int yc = yPlane.bytes[yIdx], uc = uPlane.bytes[uvIdx], vc = vPlane.bytes[uvIdx];
      int r = (yc + 1.370705 * (vc - 128)).toInt();
      int g = (yc - 0.337633 * (uc - 128) - 0.698001 * (vc - 128)).toInt();
      int b = (yc + 1.732446 * (uc - 128)).toInt();
      final int outIdx = (y * w + x) * 3;
      out[outIdx] = r.clamp(0, 255); out[outIdx+1] = g.clamp(0, 255); out[outIdx+2] = b.clamp(0, 255);
    }
  }
  return out;
}

Uint8List _resizeRgbNearest(Uint8List rgb, int srcW, int srcH, int dstW, int dstH) {
  final out = Uint8List(dstW * dstH * 3);
  for (int y = 0; y < dstH; y++) {
    final sy = (y * srcH / dstH).floor();
    for (int x = 0; x < dstW; x++) {
      final sx = (x * srcW / dstW).floor();
      final si = (sy * srcW + sx) * 3; final di = (y * dstW + x) * 3;
      out[di] = rgb[si]; out[di+1] = rgb[si+1]; out[di+2] = rgb[si+2];
    }
  }
  return out;
}
