/**
 * 纯前端 JPEG 元数据无损提取与回写模块（EXIF / GPS / XMP / GPano）
 * =====================================================================
 * 解决浏览器 Canvas.toBlob() 导出会清空全部 EXIF、GPS 坐标与 Insta360
 * GPano 360° 全景标签的问题。
 *
 * 特性：
 *  1. 零第三方依赖，纯 DataView 二进制段解析，毫秒级耗时；
 *  2. 完整提取并回写 APP1（EXIF + XMP/GPano）、APP2（ICC 色彩配置）等段；
 *  3. 自动规范化 EXIF Orientation 为 1（避免浏览器已扶正像素后二次旋转）；
 *  4. 尺寸变化时自动同步更新 GPano:FullPanoWidthPixels / HeightPixels 等标签；
 *  5. 自动检测 360° 等距柱状全景标识（GPano:ProjectionType="equirectangular"）。
 */
(function (root, factory) {
  if (typeof define === 'function' && define.amd) { define([], factory); }
  else if (typeof module === 'object' && module.exports) { module.exports = factory(); }
  else { root.JpegMetadata = factory(); }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var XMP_HEADER = 'http://ns.adobe.com/xap/1.0/\0';

  function bytesToAscii(u8, start, len) {
    var out = '';
    var end = Math.min(u8.length, start + len);
    for (var i = start; i < end; i++) out += String.fromCharCode(u8[i]);
    return out;
  }

  function decodeUtf8(u8) {
    if (typeof TextDecoder !== 'undefined') {
      return new TextDecoder('utf-8', { fatal: false }).decode(u8);
    }
    var s = '';
    for (var i = 0; i < u8.length; i++) s += String.fromCharCode(u8[i]);
    return s;
  }

  function encodeUtf8(str) {
    if (typeof TextEncoder !== 'undefined') {
      return new TextEncoder().encode(str);
    }
    var arr = new Uint8Array(str.length);
    for (var i = 0; i < str.length; i++) arr[i] = str.charCodeAt(i) & 0xff;
    return arr;
  }

  /**
   * 将 EXIF 段内的 Orientation 标签（Tag 0x0112）安全置为 1，
   * 避免 createImageBitmap/Image 已按 EXIF 扶正后被二次旋转。
   */
  function normalizeExifOrientation(segmentBytes) {
    var copy = new Uint8Array(segmentBytes);
    if (copy.length < 18) return copy;
    // 段结构：[FF E1] [lenHi lenLo] ["Exif\0\0"] [TIFF header...]
    if (bytesToAscii(copy, 4, 6) !== 'Exif\0\0') return copy;
    var tiffStart = 10;
    var view = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
    var endian = bytesToAscii(copy, tiffStart, 2);
    var little = endian === 'II';
    if (!little && endian !== 'MM') return copy;
    if (view.getUint16(tiffStart + 2, little) !== 0x002a) return copy;
    var ifd0Offset = view.getUint32(tiffStart + 4, little);
    var ifdPos = tiffStart + ifd0Offset;
    if (ifdPos + 2 > copy.length) return copy;
    var numEntries = view.getUint16(ifdPos, little);
    for (var i = 0; i < numEntries; i++) {
      var entry = ifdPos + 2 + i * 12;
      if (entry + 12 > copy.length) break;
      var tag = view.getUint16(entry, little);
      if (tag === 0x0112) { // Orientation
        var type = view.getUint16(entry + 2, little);
        if (type === 3) { // SHORT
          view.setUint16(entry + 8, 1, little);
        }
        break;
      }
    }
    return copy;
  }

  /**
   * 若图像尺寸变化，同步更新 XMP 中的 GPano 宽高标签
   */
  function updateGpanoDimensions(segmentBytes, newWidth, newHeight) {
    if (!newWidth || !newHeight) return new Uint8Array(segmentBytes);
    var headerLen = 4 + XMP_HEADER.length;
    if (segmentBytes.length <= headerLen) return new Uint8Array(segmentBytes);
    if (bytesToAscii(segmentBytes, 4, XMP_HEADER.length) !== XMP_HEADER) {
      return new Uint8Array(segmentBytes);
    }
    var xmlStr = decodeUtf8(segmentBytes.subarray(headerLen));
    if (xmlStr.indexOf('GPano:') === -1) return new Uint8Array(segmentBytes);

    var updated = xmlStr
      .replace(/(GPano:FullPanoWidthPixels=)"\d+"/g, '$1"' + newWidth + '"')
      .replace(/(GPano:FullPanoHeightPixels=)"\d+"/g, '$1"' + newHeight + '"')
      .replace(/(GPano:CroppedAreaImageWidthPixels=)"\d+"/g, '$1"' + newWidth + '"')
      .replace(/(GPano:CroppedAreaImageHeightPixels=)"\d+"/g, '$1"' + newHeight + '"')
      .replace(/(<GPano:FullPanoWidthPixels>)\d+(<\/GPano:FullPanoWidthPixels>)/g, '$1' + newWidth + '$2')
      .replace(/(<GPano:FullPanoHeightPixels>)\d+(<\/GPano:FullPanoHeightPixels>)/g, '$1' + newHeight + '$2')
      .replace(/(<GPano:CroppedAreaImageWidthPixels>)\d+(<\/GPano:CroppedAreaImageWidthPixels>)/g, '$1' + newWidth + '$2')
      .replace(/(<GPano:CroppedAreaImageHeightPixels>)\d+(<\/GPano:CroppedAreaImageHeightPixels>)/g, '$1' + newHeight + '$2');

    if (updated === xmlStr) return new Uint8Array(segmentBytes);
    var hdrBytes = encodeUtf8(XMP_HEADER);
    var xmlBytes = encodeUtf8(updated);
    var payloadLen = 2 + hdrBytes.length + xmlBytes.length;
    if (payloadLen > 65535) return new Uint8Array(segmentBytes); // 超出单段上限则原样保留

    var out = new Uint8Array(2 + payloadLen);
    out[0] = 0xff;
    out[1] = 0xe1;
    out[2] = (payloadLen >> 8) & 0xff;
    out[3] = payloadLen & 0xff;
    out.set(hdrBytes, 4);
    out.set(xmlBytes, 4 + hdrBytes.length);
    return out;
  }

  /**
   * 从原始 JPEG ArrayBuffer 提取元数据段与全景标记
   * @param {ArrayBuffer|Uint8Array} buffer
   * @returns {{ isJpeg:boolean, segments:Uint8Array[], hasExif:boolean, hasXmp:boolean, hasGpano:boolean, isEquirectangular:boolean, summary:string }}
   */
  function extract(buffer) {
    var empty = {
      isJpeg: false, segments: [], hasExif: false, hasXmp: false,
      hasGpano: false, isEquirectangular: false, summary: '无元数据'
    };
    if (!buffer) return empty;
    var u8 = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (u8.length < 4 || u8[0] !== 0xff || u8[1] !== 0xd8) return empty;

    var view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    var offset = 2;
    var segments = [];
    var hasExif = false, hasXmp = false, hasGpano = false, isEquirect = false, hasIcc = false;

    while (offset + 4 <= u8.length) {
      if (u8[offset] !== 0xff) break;
      // 跳过填充 0xFF
      while (offset < u8.length && u8[offset] === 0xff) offset++;
      if (offset >= u8.length) break;
      var markerByte = u8[offset];
      offset--; // 回到最后一个 0xFF
      var marker = 0xff00 | markerByte;

      if (marker === 0xffda || marker === 0xffd9) break; // SOS / EOI
      if (marker >= 0xffd0 && marker <= 0xffd7) { offset += 2; continue; } // RSTn
      if (offset + 4 > u8.length) break;

      var length = view.getUint16(offset + 2, false);
      if (length < 2 || offset + 2 + length > u8.length) break;

      // 保留 APP1 (EXIF / XMP / GPano) 与 APP2 (ICC_PROFILE) 及 APP13 (IPTC)
      if (marker === 0xffe1 || marker === 0xffe2 || marker === 0xffed) {
        var seg = u8.slice(offset, offset + 2 + length);
        if (marker === 0xffe1) {
          var sig6 = bytesToAscii(seg, 4, 6);
          if (sig6 === 'Exif\0\0') {
            hasExif = true;
            seg = normalizeExifOrientation(seg);
          } else if (bytesToAscii(seg, 4, XMP_HEADER.length) === XMP_HEADER) {
            hasXmp = true;
            var xml = decodeUtf8(seg.subarray(4 + XMP_HEADER.length));
            if (xml.indexOf('GPano:') !== -1) {
              hasGpano = true;
              if (/equirectangular/i.test(xml)) isEquirect = true;
            }
          }
        } else if (marker === 0xffe2) {
          if (bytesToAscii(seg, 4, 11) === 'ICC_PROFILE') hasIcc = true;
        }
        segments.push(seg);
      }

      offset += 2 + length;
    }

    var tags = [];
    if (hasExif) tags.push('EXIF/GPS');
    if (hasGpano) tags.push('GPano 360°');
    else if (hasXmp) tags.push('XMP');
    if (hasIcc) tags.push('ICC');

    return {
      isJpeg: true,
      segments: segments,
      hasExif: hasExif,
      hasXmp: hasXmp,
      hasGpano: hasGpano,
      isEquirectangular: isEquirect,
      summary: tags.length ? tags.join(' + ') : '纯 JFIF（无 EXIF/GPano）'
    };
  }

  /**
   * 将提取出的元数据段无损注入到新导出的 JPEG ArrayBuffer 中
   * @param {ArrayBuffer|Uint8Array} targetJpegBuffer 新编码的 JPEG
   * @param {{ segments:Uint8Array[] }} meta extract() 返回值
   * @param {{ width?:number, height?:number }} [dims] 新图尺寸（用于同步 GPano）
   * @returns {Uint8Array} 注入元数据后的完整 JPEG 字节流
   */
  function inject(targetJpegBuffer, meta, dims) {
    var target = targetJpegBuffer instanceof Uint8Array ? targetJpegBuffer : new Uint8Array(targetJpegBuffer);
    if (!meta || !meta.segments || !meta.segments.length) return target;
    if (target.length < 4 || target[0] !== 0xff || target[1] !== 0xd8) return target;

    // 找到目标 JPEG 中 APP0 (JFIF) 之后的插入位置，紧跟 JFIF 保留标准兼容性
    var insertPos = 2;
    if (target.length >= 6 && target[2] === 0xff && target[3] === 0xe0) {
      var app0Len = (target[4] << 8) | target[5];
      if (2 + 2 + app0Len < target.length) {
        insertPos = 2 + 2 + app0Len;
      }
    }

    var prepared = [];
    var extraBytes = 0;
    var w = dims && dims.width ? dims.width : 0;
    var h = dims && dims.height ? dims.height : 0;
    for (var i = 0; i < meta.segments.length; i++) {
      var seg = updateGpanoDimensions(meta.segments[i], w, h);
      prepared.push(seg);
      extraBytes += seg.length;
    }

    var out = new Uint8Array(target.length + extraBytes);
    out.set(target.subarray(0, insertPos), 0);
    var cursor = insertPos;
    for (var j = 0; j < prepared.length; j++) {
      out.set(prepared[j], cursor);
      cursor += prepared[j].length;
    }
    out.set(target.subarray(insertPos), cursor);
    return out;
  }

  /**
   * 便捷封装：对 canvas 导出的 JPEG Blob 注入元数据并返回新 Blob
   */
  function injectIntoBlob(blob, meta, dims) {
    if (!blob || !meta || !meta.segments || !meta.segments.length) {
      return Promise.resolve(blob);
    }
    return blob.arrayBuffer().then(function (buf) {
      var merged = inject(buf, meta, dims);
      return new Blob([merged], { type: 'image/jpeg' });
    });
  }

  return {
    extract: extract,
    inject: inject,
    injectIntoBlob: injectIntoBlob
  };
}));
