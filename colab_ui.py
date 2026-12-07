"""Interactive image-restoration controls for Google Colab."""
import io
import ipywidgets as widgets
import matplotlib.pyplot as plt
from IPython.display import display
from PIL import Image, ImageDraw

import sr_demo


def show_demo(models, device):
    from google.colab import files, output
    output.enable_custom_widget_manager()
    upload = widgets.FileUpload(accept='image/*', multiple=False, description='이미지 선택')
    example = widgets.Button(description='예제 이미지 사용', icon='image')
    method = widgets.Dropdown(options=[('우리 SRCNN 개선 모델', 'ours'),
                                       ('원본 SRCNN', 'original'),
                                       ('사전 학습 SwinIR-M', 'swinir'),
                                       ('일반 Bicubic 확대', 'bicubic')],
                              value='ours', description='복원 방식')
    ensemble = widgets.Checkbox(value=False, description='8방향 앙상블 사용 (시간이 더 걸림)')
    run = widgets.Button(description='복원하기', button_style='primary', icon='play')
    download = widgets.Button(description='결과 다운로드', icon='download', disabled=True)
    status = widgets.HTML(value='<b>이미지를 선택하거나 예제 이미지를 사용하세요.</b>')
    view = widgets.Output()
    state = {'image': None, 'result': None}

    def changed(change):
        value = change['new']
        if not value:
            return
        item = next(iter(value.values())) if isinstance(value, dict) else value[0]
        try:
            image = Image.open(io.BytesIO(bytes(item['content']))).convert('RGB')
            state.update(image=image, result=None)
            download.disabled = True
            status.value = f'<b>이미지 준비 완료: {image.width} × {image.height}</b>'
        except Exception:
            status.value = '이미지를 읽지 못했어요. 다른 파일을 선택해 주세요.'

    def use_example(_):
        image = Image.new('RGB', (64, 64), (245, 243, 237))
        draw = ImageDraw.Draw(image)
        draw.rectangle((5, 5, 58, 58), outline=(27, 64, 112), width=2)
        draw.ellipse((13, 13, 47, 47), outline=(199, 50, 38), width=2)
        draw.line((5, 57, 57, 7), fill=(25, 120, 50), width=2)
        draw.text((8, 48), 'SRCNN', fill=(20, 20, 20))
        state.update(image=image, result=None)
        download.disabled = True
        status.value = '<b>직접 만든 예제 이미지 준비 완료: 64 × 64</b>'

    def restore(_):
        with view:
            view.clear_output(wait=True)
            image = state['image']
            if image is None:
                print('먼저 이미지를 선택해 주세요.')
                return
            if max(image.size) > 512:
                print('입력 이미지의 긴 쪽을 512픽셀 이하로 준비해 주세요.')
                return
            run.disabled = True
            download.disabled = True
            try:
                print('복원 중입니다...')
                before, after, seconds = sr_demo.restore_image(
                    image, method.value, device=device,
                    model=models.get(method.value), ensemble=ensemble.value)
                state['result'] = after
                after.save('/content/복원_결과.png')
                view.clear_output(wait=True)
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                for ax, pic, title in zip(axes, (before, after), ('Bicubic', 'Restored')):
                    ax.imshow(pic)
                    ax.set_title(title)
                    ax.axis('off')
                plt.tight_layout()
                plt.show()
                print(f'입력 {image.width}×{image.height} → 출력 {after.width}×{after.height} | 복원 시간 {seconds:.2f}초')
                print('정답 이미지가 없는 업로드 사진은 PSNR·SSIM을 계산하지 않습니다.')
                download.disabled = False
            except Exception as exc:
                print('복원 중 문제가 발생했습니다:', exc)
            finally:
                run.disabled = False

    def download_result(_):
        if state['result'] is not None:
            files.download('/content/복원_결과.png')

    upload.observe(changed, names='value')
    example.on_click(use_example)
    run.on_click(restore)
    download.on_click(download_result)
    display(widgets.VBox([widgets.HTML('<h3>이미지 3배 복원 비교</h3>'), upload,
                          example, status, method, ensemble, widgets.HBox([run, download]), view]))
