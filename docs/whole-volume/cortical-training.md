# WHV-L18 · Paired training and repeatability

These offline research commands require the [separate input audit](cortical-inputs.md). Use the [paired protocol](cortical-study.md) and the same accelerator, dependencies and immutable inputs on both installations. Keep the two environment paths distinct. Use an authorized private location outside the checkout.

```sh
"$FIRST_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_train "$STUDY"
"$FIRST_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_history "$STUDY" first
"$SECOND_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_train "$STUDY" --repeat
"$FIRST_PYTHON" -Werror::RuntimeWarning -m cortex.study.cortical_history "$STUDY" compare
```

Both [neural models](../../cortex/study/cortical_models.py) use the same ten whole-volume channels, 20 learned features, 20 focused features and eight regional fields as V. The full forward pass also carries a 49th spatial channel containing the temporal field. Matched gives that channel a constant zero contribution. Temporal reads its global average using a training-only scale and a nonnegative coefficient on the negated share. Averaging on the regular grid, left-right reversal and the specified padded translations conserve the integral. The training pass takes advantage of this property. Scoring must verify the full field against the reduced path.

The [training code](../../cortex/study/cortical_train.py) stores the minibatch order digest, random generator state digest, both logits and total weighted objective for each epoch. Each installation runs 42 neural fits and 35 regression fits. The [independent history check](../../cortex/study/cortical_history.py) recomputes training membership, weights, minibatch permutations, losses, effective sample sizes and regression optimality. It compares the paired initialization and random streams, then checks all parameters, controls and histories across installations. Predictions remain separate. An optimizer difference stops assessment for review.

[Synthetic tests](../../tests/whole_volume/test_cortical_training.py) check groups excluded from training, changes in availability, supervision of the local image branch, measurement scaling, explicitly pooled inference, shifted and flipped inputs, checkpoint replacement and loss reconstruction. These tests establish software behavior on manufactured data. They give no estimate of disease recognition.
