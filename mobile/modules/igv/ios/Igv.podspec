Pod::Spec.new do |s|
  s.name           = 'Igv'
  s.version        = '0.1.0'
  s.summary        = 'IronGeometryVisualizer view for Expo'
  s.license        = 'MIT OR Apache-2.0'
  s.author         = 'Nervosys'
  s.homepage       = 'https://github.com/nervosys/IronGeometryVisualizer'
  s.platforms      = { :ios => '16.4' }
  s.swift_version  = '5.9'
  s.source         = { git: 'https://github.com/nervosys/IronGeometryVisualizer.git' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  s.source_files = '*.{h,swift}'
  s.public_header_files = 'igv_mobile.h'
  # Built, not checked in: `npm run rust:ios` in mobile/ (needs macOS).
  s.vendored_frameworks = 'IgvMobile.xcframework'
  s.frameworks = 'Metal', 'QuartzCore'
  s.pod_target_xcconfig = { 'DEFINES_MODULE' => 'YES' }
end
